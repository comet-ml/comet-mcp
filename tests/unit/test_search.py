"""
Unit tests for experiment search: the _search_experiments helper (paging,
fallback to API.query), query variable resolution, the tools that use them,
and the comet_ml cache setting.
"""

from unittest.mock import Mock, patch

import pytest
from comet_ml.query import Metric, Parameter, Tag

from comet_mcp import tools
from comet_mcp.session import SessionContext, session_context
from comet_mcp.tools import (
    SEARCH_PAGE_SIZE,
    _query_uses_or,
    _resolve_query_variable,
    _search_experiments,
    find_tagged_experiments,
    query_experiments,
)


def _experiments(count, start=0):
    exps = []
    for i in range(start, start + count):
        exp = Mock()
        exp.id = f"exp{i}"
        exps.append(exp)
    return exps


class TestQueryUsesOr:
    def test_single_condition(self):
        assert _query_uses_or(Parameter("lr") < 0.01) is False

    def test_tag(self):
        assert _query_uses_or(Tag("baseline")) is False

    def test_and(self):
        assert _query_uses_or((Parameter("lr") < 0.01) & (Metric("loss") < 1)) is False

    def test_or(self):
        assert _query_uses_or((Parameter("lr") < 0.01) | (Metric("loss") < 1)) is True

    def test_nested_or(self):
        query = (Parameter("a") == 1) & ((Parameter("b") == 2) | (Parameter("c") == 3))
        assert _query_uses_or(query) is True

    def test_not_of_and_is_or(self):
        # comet_ml rewrites ~(A & B) as ~A | ~B
        assert _query_uses_or(~((Parameter("lr") < 0.01) & (Metric("loss") < 1)))


class TestSearchExperiments:
    @patch("comet_mcp.tools.SUPPORTS_PAGED_QUERIES", True)
    def test_reads_all_pages(self):
        api = Mock()
        api.search.side_effect = [
            _experiments(SEARCH_PAGE_SIZE, 0),
            _experiments(SEARCH_PAGE_SIZE, 100),
            _experiments(30, 200),
        ]

        result = _search_experiments(api, "ws", "proj", Tag("t"))

        assert len(result) == 2 * SEARCH_PAGE_SIZE + 30
        assert len({e.id for e in result}) == len(result)
        pages = [call.kwargs["page"] for call in api.search.call_args_list]
        assert pages == [1, 2, 3]
        api.query.assert_not_called()

    @patch("comet_mcp.tools.SUPPORTS_PAGED_QUERIES", True)
    def test_stops_on_empty_page(self):
        api = Mock()
        api.search.side_effect = [_experiments(SEARCH_PAGE_SIZE), []]

        result = _search_experiments(api, "ws", "proj", Tag("t"))

        assert len(result) == SEARCH_PAGE_SIZE
        assert api.search.call_count == 2

    @patch("comet_mcp.tools.SUPPORTS_PAGED_QUERIES", True)
    def test_max_results_stops_early(self):
        api = Mock()
        api.search.side_effect = [
            _experiments(SEARCH_PAGE_SIZE, 0),
            _experiments(SEARCH_PAGE_SIZE, 100),
        ]

        result = _search_experiments(api, "ws", "proj", Tag("t"), max_results=50)

        assert [e.id for e in result] == [f"exp{i}" for i in range(50)]
        assert api.search.call_count == 1

    @patch("comet_mcp.tools.SUPPORTS_PAGED_QUERIES", True)
    def test_or_query_uses_search(self):
        api = Mock()
        api.search.return_value = _experiments(2)
        query = (Parameter("lr") < 0.01) | (Metric("loss") < 1)

        result = _search_experiments(api, "ws", "proj", query)

        assert len(result) == 2
        api.search.assert_called_once_with(
            "ws", "proj", query, page=1, page_size=SEARCH_PAGE_SIZE
        )

    @patch("comet_mcp.tools.SUPPORTS_PAGED_QUERIES", False)
    def test_falls_back_to_query(self):
        api = Mock()
        api.query.return_value = _experiments(3)
        query = (Parameter("lr") < 0.01) & (Metric("loss") < 1)

        result = _search_experiments(api, "ws", "proj", query)

        assert len(result) == 3
        api.query.assert_called_once_with("ws", "proj", query)
        api.search.assert_not_called()

    @patch("comet_mcp.tools.SUPPORTS_PAGED_QUERIES", False)
    def test_fallback_rejects_or(self):
        api = Mock()
        query = (Parameter("lr") < 0.01) | (Metric("loss") < 1)

        with pytest.raises(ValueError, match="OR queries need API.search"):
            _search_experiments(api, "ws", "proj", query)
        api.query.assert_not_called()


class TestResolveQueryVariable:
    def _api(self, *variables):
        api = Mock()
        api.get_query_variables.return_value = list(variables)
        return api

    def test_unique_name(self):
        lr = Parameter("lr")
        qv, error = _resolve_query_variable(
            self._api(lr, Metric("loss")), "ws", "proj", "lr"
        )
        assert qv is lr and error is None

    def test_typed_name_picks_one(self):
        param, metric = Parameter("size"), Metric("size")
        qv, error = _resolve_query_variable(
            self._api(param, metric), "ws", "proj", "Metric:size"
        )
        assert qv is metric and error is None

    def test_ambiguous_name(self):
        qv, error = _resolve_query_variable(
            self._api(Parameter("size"), Metric("size")), "ws", "proj", "size"
        )
        assert qv is None
        assert "multiple logged types" in error
        assert "TYPE:size" in error

    def test_missing_name(self):
        qv, error = _resolve_query_variable(
            self._api(Parameter("lr")), "ws", "proj", "missing"
        )
        assert qv is None
        assert error.startswith("No experiments matching this query")


class _ToolTest:
    def setup_method(self):
        session_context.reset()
        session_context.initialize()
        from comet_mcp.tools import _clear_cache

        _clear_cache()

    def _api(self, mock_get_api, search_result):
        api = Mock()
        api.get_default_workspace.return_value = "ws"
        api.get_query_variables.return_value = [Parameter("lr"), Metric("loss")]
        api.search.return_value = search_result
        mock_get_api.return_value.__enter__.return_value = api
        return api


@patch("comet_mcp.tools.SUPPORTS_PAGED_QUERIES", True)
@patch("comet_mcp.tools.get_project_logged_item_names", return_value=["lr", "loss"])
@patch("comet_mcp.tools.validate_project", return_value={"error": None})
@patch("comet_mcp.tools.get_comet_api")
class TestQueryExperiments(_ToolTest):
    def test_returns_ids_from_search(self, mock_get_api, *_):
        api = self._api(mock_get_api, _experiments(2))

        result = query_experiments("lr", "<", "0.01", project_name="proj")

        assert result == ["exp0", "exp1"]
        args = api.search.call_args.args
        assert args[:2] == ("ws", "proj")
        api.query.assert_not_called()

    def test_no_matches_message(self, mock_get_api, *_):
        self._api(mock_get_api, [])

        result = query_experiments("lr", "<", "0.01", project_name="proj")

        assert result == (
            "No experiments matching this query were found in workspace 'ws' "
            "and project 'proj'."
        )

    def test_unknown_name_message(self, mock_get_api, *_):
        api = self._api(mock_get_api, _experiments(1))

        result = query_experiments("missing", "==", "1", project_name="proj")

        assert result.startswith("No experiments matching this query")
        api.search.assert_not_called()


@patch("comet_mcp.tools.SUPPORTS_PAGED_QUERIES", True)
@patch("comet_mcp.tools.validate_project", return_value={"error": None})
@patch("comet_mcp.tools.get_comet_api")
class TestFindTaggedExperiments(_ToolTest):
    def test_returns_ids_from_search(self, mock_get_api, _):
        api = self._api(mock_get_api, _experiments(3))

        result = find_tagged_experiments("baseline", project_name="proj")

        assert result == ["exp0", "exp1", "exp2"]
        api.search.assert_called_once()
        api.query.assert_not_called()

    def test_no_matches_message(self, mock_get_api, _):
        self._api(mock_get_api, [])

        result = find_tagged_experiments("baseline", project_name="proj")

        assert result == (
            "No experiments with the tag 'baseline' were found in workspace 'ws' "
            "and project 'proj'."
        )


def test_session_disables_comet_ml_cache():
    with patch("comet_mcp.session.API") as mock_api:
        session = SessionContext()
        session.initialize()

    mock_api.assert_called_once_with(cache=False)

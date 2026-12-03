"""
End-to-end tests for experiment search against the real comet-mcp-tests
project: query_experiments, find_tagged_experiments, and _search_experiments
with AND, OR, paging, and the API.query() fallback.

Parameters in this project are stored as string columns, so < and > on a
parameter compare strings, not numbers. These tests use == on parameters
and numeric comparisons only on metrics.
"""

from unittest.mock import patch

from comet_ml.query import Metric, Parameter

from comet_mcp import tools
from comet_mcp.session import get_comet_api
from comet_mcp.tools import (
    _clear_cache,
    _initialize,
    _search_experiments,
    find_tagged_experiments,
    query_experiments,
)

TEST_PROJECT_NAME = "comet-mcp-tests"


class TestE2ESearch:
    def setup_method(self):
        _clear_cache()
        _initialize()

    def _ids(self, query, **kwargs):
        with get_comet_api() as api:
            workspace = api.get_default_workspace()
            return {
                e.id
                for e in _search_experiments(
                    api, workspace, TEST_PROJECT_NAME, query, **kwargs
                )
            }

    def test_query_experiments_parameter_equality(self):
        result = query_experiments(
            "Parameter:learning_rate", "==", "0.001", project_name=TEST_PROJECT_NAME
        )

        assert isinstance(result, list)
        assert len(result) >= 1
        assert set(result) == self._ids(Parameter("learning_rate") == 0.001)

    def test_query_experiments_metric_comparison(self):
        result = query_experiments(
            "val_loss", "<", "1.0", project_name=TEST_PROJECT_NAME
        )

        assert isinstance(result, list)
        assert len(result) >= 1

    def test_query_experiments_no_match_message(self):
        result = query_experiments(
            "val_loss", "<", "-1000", project_name=TEST_PROJECT_NAME
        )

        assert isinstance(result, str)
        assert result.startswith("No experiments matching this query")

    def test_find_tagged_experiments_no_match_message(self):
        result = find_tagged_experiments(
            "no-such-tag-for-e2e", project_name=TEST_PROJECT_NAME
        )

        assert isinstance(result, str)
        assert "No experiments with the tag 'no-such-tag-for-e2e'" in result

    def test_and(self):
        lr = Parameter("learning_rate") == 0.001
        loss = Metric("val_loss") < 1.0

        both = self._ids(lr & loss)

        assert both == self._ids(lr) & self._ids(loss)

    def test_or_is_union(self):
        lr_low = Parameter("learning_rate") == 0.0005
        lr_high = Parameter("learning_rate") == 0.001

        either = self._ids(lr_low | lr_high)

        assert either == self._ids(lr_low) | self._ids(lr_high)
        assert len(either) > len(self._ids(lr_low))

    def test_paging_returns_every_match(self):
        query = Metric("val_loss") < 1000
        all_at_once = self._ids(query)
        assert len(all_at_once) > 2

        with patch.object(tools, "SEARCH_PAGE_SIZE", 2):
            paged = self._ids(query)

        assert paged == all_at_once

    def test_max_results(self):
        query = Metric("val_loss") < 1000

        with patch.object(tools, "SEARCH_PAGE_SIZE", 2):
            limited = self._ids(query, max_results=3)

        assert len(limited) == 3

    def test_query_fallback_matches_search(self):
        query = (Parameter("learning_rate") == 0.001) & (Metric("val_loss") < 1.0)
        searched = self._ids(query)

        with patch.object(tools, "SUPPORTS_PAGED_QUERIES", False):
            queried = self._ids(query)

        assert queried == searched

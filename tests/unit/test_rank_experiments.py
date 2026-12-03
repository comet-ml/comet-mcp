#!/usr/bin/env python3
"""Unit tests for the rank_experiments tool."""

from typing import Any, Dict, List, Optional
from unittest.mock import Mock, patch

import pytest

from comet_mcp.session import session_context
from comet_mcp.tools import _clear_cache, _lower_is_better, rank_experiments

SERVER = "https://www.comet.com"


def _series(name: str, values: List[Any]) -> Dict[str, Any]:
    return {"metricName": name, "values": values, "steps": list(range(len(values)))}


def _make_api(
    experiments: Dict[str, Dict[str, Any]],
    params: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Mock:
    """A mock comet_ml.API for one project.

    experiments maps each key to {metric name: values}.
    """
    api = Mock()
    api.server_url = SERVER
    api.get_default_workspace.return_value = "default-ws"
    api._get_project_experiments.return_value = {
        key: {"experimentKey": key, "experimentName": f"run-{key}"}
        for key in experiments
    }

    def get_metrics_for_chart(keys, metrics, parameters, full=False):
        assert full, "rank_experiments must fetch full series for exact min/max"
        return {
            key: {
                "experiment_key": key,
                "metrics": [
                    _series(name, values)
                    for name, values in experiments[key].items()
                    if name in metrics
                ],
                "params": (params or {}).get(key) if parameters else None,
            }
            for key in keys
            if key in experiments
        }

    api.get_metrics_for_chart.side_effect = get_metrics_for_chart
    return api


class TestRankExperiments:
    def setup_method(self):
        session_context.reset()
        session_context.initialize()
        _clear_cache()

    def _rank(self, api: Mock, **kwargs: Any) -> Dict[str, Any]:
        with patch("comet_mcp.tools.get_comet_api") as mock_get_api:
            mock_get_api.return_value.__enter__.return_value = api
            return rank_experiments(**kwargs)

    def test_ranks_accuracy_highest_first(self):
        api = _make_api(
            {
                "a": {"val_acc": [0.5, 0.7, 0.6]},
                "b": {"val_acc": [0.8, 0.9, 0.85]},
                "c": {"val_acc": [0.1, 0.2]},
                "d": {"loss": [1.0]},
            },
            params={"a": {"lr": "0.1"}, "b": {"lr": "0.01"}},
        )

        result = self._rank(
            api,
            project_name="proj",
            workspace="ws",
            metric_names=["val_acc"],
            parameter_names=["lr"],
        )

        assert result["workspace"] == "ws"
        assert result["project"] == "proj"
        assert result["sort_by"] == "val_acc"
        assert result["direction"] == "max"
        assert result["experiments_considered"] == 4
        # d never logged val_acc: left out, not ranked as zero
        assert result["experiments_with_metric"] == 3
        assert [row["id"] for row in result["experiments"]] == ["b", "a", "c"]

        best = result["experiments"][0]
        assert best == {
            "rank": 1,
            "id": "b",
            "name": "run-b",
            "url": f"{SERVER}/ws/proj/b",
            "metrics": {"val_acc": {"last": 0.85, "min": 0.8, "max": 0.9, "points": 3}},
            "parameters": {"lr": "0.01"},
        }
        assert result["experiments"][2]["parameters"] == {}

    def test_auto_direction_ranks_loss_lowest_first(self):
        api = _make_api(
            {"a": {"val_loss": [2.0, 0.5, 0.9]}, "b": {"val_loss": [1.0, 0.7]}}
        )

        result = self._rank(api, project_name="proj", metric_names=["val_loss"])

        assert result["direction"] == "min"
        assert [row["id"] for row in result["experiments"]] == ["a", "b"]
        # final is the last value, not the best one
        assert result["experiments"][0]["metrics"]["val_loss"]["last"] == 0.9

    def test_explicit_direction_overrides_name(self):
        api = _make_api({"a": {"loss": [1.0]}, "b": {"loss": [2.0]}})

        result = self._rank(
            api, project_name="proj", metric_names=["loss"], direction="MAX"
        )

        assert result["direction"] == "max"
        assert [row["id"] for row in result["experiments"]] == ["b", "a"]

    def test_uses_default_workspace(self):
        api = _make_api({"a": {"acc": [1.0]}})

        result = self._rank(api, project_name="proj", metric_names=["acc"])

        assert result["workspace"] == "default-ws"
        api._get_project_experiments.assert_called_once_with("default-ws", "proj")
        assert result["experiments"][0]["url"] == f"{SERVER}/default-ws/proj/a"

    def test_sort_by_another_metric_fetches_it(self):
        api = _make_api(
            {
                "a": {"acc": [0.9], "loss": [0.3]},
                "b": {"acc": [0.8], "loss": [0.1]},
            }
        )

        result = self._rank(
            api, project_name="proj", metric_names=["acc"], sort_by="loss"
        )

        assert result["sort_by"] == "loss"
        assert result["direction"] == "min"
        assert [row["id"] for row in result["experiments"]] == ["b", "a"]
        assert set(result["experiments"][0]["metrics"]) == {"acc", "loss"}

    def test_skips_values_that_are_not_finite_numbers(self):
        api = _make_api(
            {
                "a": {"acc": [None, float("nan"), "0.5", 0.4]},
                "b": {"acc": [float("inf"), None]},
            }
        )

        result = self._rank(api, project_name="proj", metric_names=["acc"])

        assert result["experiments_with_metric"] == 1
        assert result["experiments"][0]["metrics"]["acc"] == {
            "last": 0.4,
            "min": 0.4,
            "max": 0.5,
            "points": 2,
        }

    def test_asks_for_experiments_in_chunks(self):
        experiments = {f"e{i:03d}": {"acc": [i]} for i in range(250)}
        api = _make_api(experiments)

        result = self._rank(api, project_name="proj", metric_names=["acc"], limit=3)

        assert api.get_metrics_for_chart.call_count == 3
        sizes = [len(call.args[0]) for call in api.get_metrics_for_chart.call_args_list]
        assert sizes == [100, 100, 50]
        assert result["experiments_considered"] == 250
        assert [row["id"] for row in result["experiments"]] == ["e249", "e248", "e247"]

    def test_experiment_ids_limit_the_ranking(self):
        api = _make_api({"a": {"acc": [1.0]}, "b": {"acc": [2.0]}, "c": {"acc": [3]}})

        result = self._rank(
            api, project_name="proj", metric_names=["acc"], experiment_ids=["a", "b"]
        )

        assert result["experiments_considered"] == 2
        assert [row["id"] for row in result["experiments"]] == ["b", "a"]

    @pytest.mark.parametrize(
        "limit, expected", [(0, 10), (None, 10), (-5, 1), (500, 50)]
    )
    def test_limit_is_kept_in_range(self, limit, expected):
        api = _make_api({f"e{i}": {"acc": [i]} for i in range(60)})

        result = self._rank(api, project_name="proj", metric_names=["acc"], limit=limit)

        assert len(result["experiments"]) == expected

    def test_empty_project(self):
        api = _make_api({})

        result = self._rank(api, project_name="proj", metric_names=["acc"])

        assert result["experiments_considered"] == 0
        assert result["experiments"] == []
        api.get_metrics_for_chart.assert_not_called()

    def test_rejects_bad_arguments(self):
        api = _make_api({"a": {"acc": [1.0]}})

        with pytest.raises(ValueError, match="metric_names"):
            self._rank(api, project_name="proj", metric_names=[])
        with pytest.raises(ValueError, match="direction"):
            self._rank(api, project_name="proj", metric_names=["acc"], direction="best")


@pytest.mark.parametrize(
    "name",
    [
        "loss",
        "val_loss",
        "train/loss",
        "error_rate",
        "val_err",
        "val_mse",
        "rmse",
        "perplexity",
        "test_ppl",
        "nll",
        "WER",
        "edit_distance",
    ],
)
def test_lower_is_better(name):
    assert _lower_is_better(name)


@pytest.mark.parametrize(
    "name",
    [
        "accuracy",
        "val_acc",
        "f1",
        "auc",
        "power",
        "lower_bound",
        "precision",
        "recall",
        "mean_reward",
    ],
)
def test_higher_is_better(name):
    assert not _lower_is_better(name)

"""Heatmap settings on the Evaluate page's Misclassified tab."""

from __future__ import annotations

import pytest

from mb.models.types import EvaluateSubcommand
from ui.pages.evaluate_page import EvaluatePage


@pytest.mark.ui
def test_heatmap_settings_reach_the_command_line_and_are_restored(qtbot) -> None:
    page = EvaluatePage()
    qtbot.addWidget(page)
    sub = EvaluateSubcommand.MISCLASSIFIED

    page.mis_explain_dir.setText("")
    argv = page._argv_for(sub, dry_run=False)
    assert "--explain-dir" not in argv and "--explain-max" not in argv

    page.mis_explain_dir.setText("heatmaps")
    page.mis_explain_max.setValue(20)
    argv = page._argv_for(sub, dry_run=False)
    assert argv[argv.index("--explain-dir") + 1] == "heatmaps"
    assert argv[argv.index("--explain-max") + 1] == "20"
    assert "--explain-dir" not in page._argv_for(EvaluateSubcommand.METRICS, dry_run=False)

    other = EvaluatePage()
    qtbot.addWidget(other)
    other.restore_gui_state(page.collect_gui_state())
    assert other.mis_explain_dir.text() == "heatmaps"
    assert other.mis_explain_max.value() == 20

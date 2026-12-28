"""Progress and cancellation inside evaluation loops."""

from __future__ import annotations

from typing import Any, List, Union

from mb.cancellation import check_cancel_event
from mb.evaluate._contracts import CompareRequest, MetricsRequest
from mb.utils.translations import _


def report_images(req: Union[MetricsRequest, CompareRequest], done: int, total: int) -> None:
    """Note that *done* of *total* images are scored; raises when *req* was cancelled."""
    check_cancel_event(req.cancel_event)
    if req.progress is not None:
        req.progress(
            _("Evaluated {n} of {total} images").format(n=done, total=total),
            done / total if total else None,
        )


def keras_predict_callbacks(req: MetricsRequest, total: int) -> List[Any]:
    """Callbacks for ``model.predict`` that call :func:`report_images` after each batch."""
    if req.cancel_event is None and req.progress is None:
        return []
    from tensorflow import keras

    class _ReportImages(keras.callbacks.Callback):
        def on_predict_batch_end(self, batch: int, logs: Any = None) -> None:
            report_images(req, min((batch + 1) * req.batch_size, total), total)

    return [_ReportImages()]

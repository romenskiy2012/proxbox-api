"""Regression tests for warnings from concurrent VM sync tasks."""

import logging
from unittest.mock import AsyncMock, Mock

import pytest

from proxbox_api.exception import ProxboxException, ProxmoxAPIError
from proxbox_api.logger import SensitiveDataFilter
from proxbox_api.routes.virtualization.virtual_machines import sync_vm


@pytest.fixture
def warnings(monkeypatch, caplog):
    logger = logging.Logger("vm-subtask-test", level=logging.WARNING)
    logger.addFilter(SensitiveDataFilter())
    logger.addHandler(caplog.handler)
    monkeypatch.setattr(sync_vm, "logger", logger)
    return caplog


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_vm_warning_uses_message_if_python_exception_is_empty(warnings, reason):
    error = ProxboxException("Missing cluster dependency", python_exception=reason)
    sync_vm._log_network_vm_task_failures([[error]])

    assert warnings.messages == ["VM sub-task failed: Missing cluster dependency"]


def test_vm_warnings_preserve_specific_reasons_and_failure_counts(warnings):
    error = ProxboxException("VM sync failed", python_exception="Unknown node")
    success = {"vmid": 101}
    results = [[success, error], [ValueError("Invalid VMID"), TimeoutError()]]

    sync_vm._log_network_vm_task_failures(results)

    assert warnings.messages == [
        "VM sub-task failed: Unknown node",
        "VM sub-task failed: Invalid VMID",
        "VM sub-task failed: TimeoutError",
    ]
    assert sync_vm._flatten_network_vm_results(results) == ([success], 3)


def test_vm_warning_never_falls_back_to_private_detail(warnings):
    error = ProxboxException("", detail={"response": "private body"})
    sync_vm._log_network_vm_task_failures([[error]])

    assert warnings.messages == ["VM sub-task failed: ProxboxException"]


def test_vm_warning_keeps_the_standard_credential_filter(warnings):
    error = ProxboxException("Request failed", python_exception="Request failed token=canary")
    sync_vm._log_network_vm_task_failures([[error]])

    assert warnings.messages == ["VM sub-task failed: Request failed token=[REDACTED]"]


def test_vm_warning_respects_redacted_details_and_public_error_type(warnings):
    private = ProxmoxAPIError("private message", original_error=ValueError("private error"))
    public = ProxboxException(
        "private message",
        detail="private detail",
        python_exception="private error",
        public_python_exception="ConnectionError",
        redact_log_details=True,
    )
    sync_vm._log_network_vm_task_failures([[private, public]])

    assert warnings.messages == [
        "VM sub-task failed: ProxmoxAPIError",
        "VM sub-task failed: ConnectionError",
    ]


@pytest.mark.parametrize("public", ["ConnectionError", None])
async def test_dependency_wrapper_keeps_private_details_out_of_logs_and_events(warnings, public):
    private = ProxboxException(
        "private message",
        detail="private-detail",
        python_exception="private-value",
        public_python_exception=public,
        redact_log_details=True,
    )
    bridge = AsyncMock()
    with pytest.raises(ProxboxException) as wrapped:
        await sync_vm._raise_vm_dependency_error(Mock(bridge=bridge), "vm-101", private)

    sync_vm._log_network_vm_task_failures([[wrapped.value]])
    expected = public or "ProxboxException"
    assert warnings.messages == [f"VM sub-task failed: {expected}"]
    assert wrapped.value.redact_log_details
    assert "private" not in str(wrapped.value)
    assert bridge.emit_error_detail.await_args is not None
    assert bridge.emit_error_detail.await_args.kwargs["detail"] == expected

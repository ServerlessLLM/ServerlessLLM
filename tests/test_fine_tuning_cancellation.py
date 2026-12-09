import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import ray

from sllm import controller as controller_module
from sllm.app_lib import create_app
from sllm.controller import SllmController


class EndSchedulerPoll(Exception):
    pass


@pytest.fixture(scope="module")
def local_ray():
    ray.init(
        address="local",
        num_cpus=2,
        num_gpus=0,
        include_dashboard=False,
    )
    yield
    ray.shutdown()


@pytest.fixture
def controller(local_ray):
    instance = SllmController()
    yield instance
    ray.kill(instance.ft_job_store)


async def cancel_job(controller, job_id):
    actor = SimpleNamespace(
        cancel_ft_job=SimpleNamespace(
            remote=AsyncMock(side_effect=controller.cancel_ft_job)
        )
    )

    transport = httpx.ASGITransport(app=create_app())

    with patch("sllm.app_lib.ray.get_actor", return_value=actor):
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.post(
                f"/v1/fine_tuning/jobs/{job_id}/cancel"
            )

    assert response.status_code == 200
    return response.json()


async def run_scheduler_poll(controller, resources):
    with patch.object(
        controller_module.ray,
        "available_resources",
        return_value=resources,
    ), patch.object(
        controller_module,
        "asyncio",
        SimpleNamespace(
            sleep=AsyncMock(side_effect=EndSchedulerPoll)
        ),
    ):
        with pytest.raises(EndSchedulerPoll):
            await controller._process_ft_jobs()


def test_cancel_pending_job_before_gpu_available(controller):
    async def run():
        job_id = await controller.register_ft_job(
            {"model": "test-model", "num_cpus": 1, "num_gpus": 1}
        )

        with patch.object(
            controller, "_start_ft_job", new_callable=AsyncMock
        ) as start_job:

            await run_scheduler_poll(
                controller, {"CPU": 2, "GPU": 0}
            )
            start_job.assert_not_awaited()

            response = await cancel_job(controller, job_id)
            assert response["status"] == "cancelled"

            job = await controller.get_ft_job_status(job_id)
            assert job["status"] == "cancelled"

            pending = (
                await controller.ft_job_store.get_pending_jobs.remote()
            )
            assert job_id not in pending

            await run_scheduler_poll(
                controller, {"CPU": 2, "GPU": 1}
            )
            start_job.assert_not_awaited()

    asyncio.run(run())


def test_cancel_job_with_stale_scheduler_snapshot(controller):
    async def run():
        job_id = await controller.register_ft_job(
            {"model": "test-model", "num_cpus": 1, "num_gpus": 1}
        )

        store = controller.ft_job_store
        snapshot = await store.get_pending_jobs.remote()

        assert job_id in snapshot

        response = await cancel_job(controller, job_id)
        assert response["status"] == "cancelled"

        stale_store = SimpleNamespace(
            get_pending_jobs=SimpleNamespace(
                remote=AsyncMock(return_value=snapshot)
            ),
            update_status=store.update_status,
            get_job=store.get_job,
        )

        with patch.object(
            controller, "ft_job_store", stale_store
        ), patch.object(
            controller, "_start_ft_job", new_callable=AsyncMock
        ) as start_job:

            await run_scheduler_poll(
                controller, {"CPU": 2, "GPU": 1}
            )
            start_job.assert_not_awaited()

        job = await controller.get_ft_job_status(job_id)
        assert job["status"] == "cancelled"

    asyncio.run(run())


@pytest.mark.parametrize(
    "status", ["completed", "failed", "cancelled"]
)
def test_cancel_returns_actual_terminal_status(controller, status):
    async def run():
        job_id = await controller.register_ft_job(
            {"model": "test-model"}
        )

        await controller.ft_job_store.update_status.remote(
            job_id, status
        )

        response = await cancel_job(controller, job_id)

        assert response["status"] == status
        job = await controller.get_ft_job_status(job_id)
        assert job["status"] == status

    asyncio.run(run())


def test_pending_job_can_still_be_scheduled(controller):
    async def run():
        job_id = await controller.register_ft_job(
            {"model": "test-model"}
        )

        with patch.object(
            controller, "_start_ft_job", new_callable=AsyncMock
        ) as start_job:
            await run_scheduler_poll(
                controller, {"CPU": 2, "GPU": 1}
            )

            start_job.assert_awaited_once()
            assert start_job.call_args.args[0] == job_id

            job = await controller.get_ft_job_status(job_id)
            assert job["status"] == "running"

    asyncio.run(run())

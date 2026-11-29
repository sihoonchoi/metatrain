import pytest
import torch

from metatrain.soap_bpnn import __model__
from metatrain.utils.data import DatasetInfo, read_systems
from metatrain.utils.data.target_info import get_energy_target_info
from metatrain.utils.evaluate_model import evaluate_model
from metatrain.utils.neighbor_lists import (
    get_requested_neighbor_lists,
    get_system_with_neighbor_lists,
)

from ..conftest import MODEL_HYPERS, RESOURCES_PATH


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("exported", [True, False])
@pytest.mark.parametrize("positions_gradients", [True, False])
def test_evaluate_model(training, exported, positions_gradients):
    """Test that the evaluate_model function works as intended."""

    systems = read_systems(RESOURCES_PATH / "carbon_reduced_100.xyz")[:2]

    atomic_types = set(
        torch.unique(torch.concatenate([system.types for system in systems]))
    )

    targets = {
        "energy": get_energy_target_info(
            "energy",
            {"unit": "eV"},
            add_position_gradients=positions_gradients,
            add_strain_gradients=True,
        )
    }

    dataset_info = DatasetInfo(
        length_unit="angstrom", atomic_types=atomic_types, targets=targets
    )
    model = __model__(hypers=MODEL_HYPERS, dataset_info=dataset_info)

    if exported:
        model = model.export()

    requested_neighbor_lists = get_requested_neighbor_lists(model)
    systems = [
        get_system_with_neighbor_lists(system, requested_neighbor_lists)
        for system in systems
    ]

    systems = [system.to(torch.float32) for system in systems]
    outputs = evaluate_model(
        model, systems, targets, is_training=training, check_consistency=True
    )

    assert isinstance(outputs, dict)
    assert "energy" in outputs
    block = outputs["energy"].block()
    assert ("positions" in block.gradients_list()) == positions_gradients
    if positions_gradients:
        assert block.gradient("positions").values.requires_grad == training
    assert "strain" in block.gradients_list()
    stress = block.gradient("strain").values
    assert torch.isfinite(stress).all()
    assert stress.requires_grad == training

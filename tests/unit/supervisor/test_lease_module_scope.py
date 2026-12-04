from factory.generation import lease as generation_lease
from factory.supervisor import lease as supervisor_lease


def test_each_lease_module_names_the_other_and_its_resource():
    generation = generation_lease.__doc__ or ""
    supervisor = supervisor_lease.__doc__ or ""
    assert "factory.supervisor.lease" in generation
    assert "GPU/provider generation slot" in generation
    assert "factory.generation.lease" in supervisor
    assert "Blender geometry writers" in supervisor

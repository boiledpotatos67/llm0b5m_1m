# Lets pytest import the llm0b_0m package from the project root.


def pytest_configure(config):
    config.addinivalue_line("filterwarnings", "ignore:torch.distributed is disabled:UserWarning")

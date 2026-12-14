"""Shared paths for the database notebooks; change input_data_folder when relocating inputs."""

from pathlib import Path

analysis_folder = Path(__file__).resolve().parent
repository_folder = analysis_folder.parents[1]
input_data_folder = analysis_folder / "data"
output_folder = repository_folder / "outputs" / "database_analysis"
base_plot_folder = output_folder / "plots"
intermediate_output_folder = output_folder / "intermediate_outputs"
prepared_data_folder = intermediate_output_folder / "0_database_preparation"
output_tables_folder = output_folder / "output_tables"
main_screen_output_folder = repository_folder / "outputs" / "main_screen" / "output_tables"


def setup_folders():
    """Create only this analysis's output directories."""
    for folder in [base_plot_folder, prepared_data_folder, output_tables_folder]:
        folder.mkdir(parents=True, exist_ok=True)


def require_file(path, description):
    """Require an explicitly named input file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}. See README.md for the required inputs.")
    return path

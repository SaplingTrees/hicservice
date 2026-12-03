import json
import itertools
import re

from pathlib import Path
from datetime import datetime

from playwright.sync_api import (
    sync_playwright,
    TimeoutError as PlaywrightTimeoutError,
    Page
)

from metric_testing.experiment import run_experiment as run_metric_experiment
from metrics.schemas import DatasetGraphRequest, LayoutParameters
from experiments.ResultsExporter import export_results

class BackendUnavailableError(Exception):
    """Raised when the backend server is not reachable."""
    pass

# ---------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------

EXPERIMENTS_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENTS_ROOT / "results"


def load_config(config_path: str) -> dict:
    """Load an experiment configuration from a JSON file."""

    path = Path(config_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def generate_parameter_combinations(config: dict):
    """
    Generate all combinations of visualization parameters.

    For example:
        layout = ["kamada", "spring"]
        close_weight = [2, 3]

    Produces four combinations.
    """

    parameters = config["visualization"]

    names = list(parameters.keys())
    values = list(parameters.values())

    for combination in itertools.product(*values):
        yield dict(zip(names, combination))


def create_experiment_directory(config: dict) -> Path:
    """Create a directory for this experiment's results."""

    experiment_name = config.get("experiment_name", "experiment")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Avoid unsafe characters in directory names.
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", experiment_name)

    directory = RESULTS_DIR / f"{safe_name}_{timestamp}"
    directory.mkdir(parents=True, exist_ok=True)

    return directory

def cleanup_empty_directory(directory: Path):
    """Remove the directory if it is empty."""

    try:
        directory.rmdir()
        print(f"Removed empty directory: {directory}")
    except OSError:
        # Directory is not empty or cannot be removed.
        pass


# ---------------------------------------------------------
# Frontend interaction using Playwright
# ---------------------------------------------------------

def open_frontend(page: Page, frontend_url: str):
    """Open the frontend in the browser."""

    print(f"Opening frontend: {frontend_url}")

    page.goto(frontend_url, wait_until="load")

    # Force short explicit wait for the page to load completely
    page.wait_for_timeout(500)

    # Optional: wait for a known element that indicates
    # that the application has loaded.
    #
    # Example:
    # page.get_by_role("heading", name="Hi-C Visualizer").wait_for()
    choice_button = page.locator(".predefined-btn")

    choice_button.wait_for(
        state="visible",
        timeout=60000
    )
    
    if (choice_button.is_disabled()):
        raise BackendUnavailableError(
            "Backend server is not reachable. "
            "Please ensure the backend is running."
        )


def configure_dataset(page: Page, dataset: dict):
    """
    Configure the dataset controls in the frontend.

    """

    if (not page.locator(".predefined-btn").is_visible()):
        page.locator(".side-panel-toggle").click()
        page.locator('.import-btn[title="Select a predefined online dataset"]').click()

    else:
        page.locator(".predefined-btn").click()

    page.locator(".select-wrapper", has=page.locator("#dataset-selector")).get_by_role("combobox").select_option(label=str(dataset["identifier"]), timeout=5000)
    page.locator(".slider-info").get_by_role("slider").fill(str(dataset["level"]), timeout=5000)
    
    page.get_by_role("button", name="Data Selection").click()

    page.locator(".dual-slider-start").fill(str(dataset["start"]), timeout=5000)
    page.locator(".dual-slider-end").fill(str(dataset["end"]), timeout=5000)

    # This works
    if (not dataset["balanced"]):
        page.locator(".custom-checkbox", has_text="Balanced matrix").click(timeout=5000)
    
    # Directly operating on checkbox element does not work; Error: Element is not visible
    #page.locator(".custom-checkbox").locator("> *").first.set_checked(dataset["balanced"], timeout=5000, force=True)
    #page.locator(".checkbox-group").get_by_role("checkbox").set_checked(dataset["balanced"], timeout=5000)
    #page.get_by_role("checkbox", name="Balanced matrix").set_checked(dataset["balanced"], timeout=5000)


def configure_visualization(page: Page, parameters: dict):
    """
    Set visualization parameters in the frontend.

    """

    page.locator(".advanced-toggle").click()

    page.locator(".select-wrapper", has=page.locator("#graph-algorithm")).get_by_role("combobox").select_option(value=str(parameters["layout"]), timeout=5000)

    if (parameters["infer_distances"]):
            page.locator(".custom-checkbox", has_text="Infer missing distances").click(timeout=5000)


    if (parameters["freq_filter"] > 0.0):
        page.locator(".custom-checkbox", has_text="Filter frequencies < threshold").click(timeout=5000)

        # Frequency filter
        page.locator('input[placeholder="0.01"]').fill(str(parameters["freq_filter"]), timeout=5000)

    if (parameters["dist_filter"] is not None):
        page.locator(".custom-checkbox", has_text="Filter distances > threshold").click(timeout=5000)

        # Distance filter
        page.locator('input[placeholder="1000"]').fill(str(parameters["dist_filter"]), timeout=5000)

    page.locator(".input-row", has=page.locator("#graph-smoothing")).locator('input[type="number"]').fill(str(parameters["close_weight"]), timeout=5000)


def generate_visualization(page: Page):
    """Click the frontend button that generates the graph."""

    page.get_by_role(
        "button",
        name="Finish"
    ).click()

    # IMPORTANT:
    # Wait for the graph to finish rendering.

    page.locator('.download-button[title="Download the 2D Graph"]').wait_for(
        state="visible",
        timeout=60000
    )



def download_visualization(page, output_path: Path):
    """Download the PNG using the frontend's existing button."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Playwright listens for a browser download event.
    # The click must happen inside expect_download().
    with page.expect_download(timeout=60000) as download_info:

        page.locator('.download-button[title="Download the 2D Graph"]').click()

    download = download_info.value

    # Save the downloaded file to our chosen location.
    download.save_as(str(output_path))

    print(f"Saved visualization: {output_path}")


# ---------------------------------------------------------
# Metric evaluation
# ---------------------------------------------------------

def evaluate_metrics(dataset: dict, parameters: dict) -> dict:
    """
    Evaluate metrics for the current graph.

    Should return a dictionary of metric names and scores.
    """

    scores = run_metric_experiment(DatasetGraphRequest.model_validate(dataset), LayoutParameters.model_validate(parameters), print_results=False)

    return scores


# ---------------------------------------------------------
# Execute one parameter combination
# ---------------------------------------------------------

def run_single_experiment(
    page,
    config: dict,
    parameters: dict,
    experiment_directory: Path,
    experiment_number: int
):
    """Generate, download and evaluate one visualization."""

    print(f"\nRunning experiment {experiment_number}")
    print(f"Parameters: {parameters}")

    # Configure the frontend.
    configure_dataset(page, config["dataset"])
    configure_visualization(page, parameters)

    # Generate and download the graph.
    generate_visualization(page)

    # Give every combination its own directory.
    run_directory = experiment_directory / f"run_{experiment_number:04d}"
    run_directory.mkdir(parents=True, exist_ok=True)

    # Save the parameters used for this particular run.
    with (run_directory / "parameters.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(parameters, file, indent=4)

    png_path = run_directory / "visualization.png"
    download_visualization(page, png_path)

    # Evaluate metrics after the visualization is saved.
    scores = evaluate_metrics(config["dataset"], parameters)

    with (run_directory / "metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(scores, file, indent=4)

    print(f"Finished experiment {experiment_number}")

    return scores


# ---------------------------------------------------------
# Run an entire experiment
# ---------------------------------------------------------

def run_experiment(config_path: str):
    """Run all parameter combinations from a configuration."""

    config = load_config(config_path)

    combinations = list(generate_parameter_combinations(config))

    print(f"\nLoaded experiment: {config.get('experiment_name')}")
    print(f"Number of combinations: {len(combinations)}")

    experiment_directory = create_experiment_directory(config)

    with sync_playwright() as playwright:

        # Launch a visible Chromium browser.
        browser = playwright.chromium.launch(headless=False)

        # accept_downloads=True allows Playwright to receive
        # files downloaded by the frontend.
        context = browser.new_context(accept_downloads=True)

        page = context.new_page()

        try:
            open_frontend(page, config.get("frontend_url", "http://localhost:5173"))

            for index, parameters in enumerate(combinations, start=1):

                try:
                    run_single_experiment(
                        page=page,
                        config=config,
                        parameters=parameters,
                        experiment_directory=experiment_directory,
                        experiment_number=index
                    )

                except BackendUnavailableError as error:
                    # Rethrow exception and let the main loop handle it.
                    raise error

                except Exception as error:
                    print(f"Experiment {index} failed: {error}")

                    # Continue with the next combination.
                    continue

        finally:
            context.close()
            browser.close()
            cleanup_empty_directory(experiment_directory)

    export_results(experiment_directory)

    print("\nExperiment finished.")
    print(f"Results saved in: {experiment_directory}")


# ---------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------

def main():
    print("================================")
    print("       Hi-C Experiment Runner")
    print("================================")

    print("Enter the path to an experiment JSON file.")
    print("Enter 'exit' to quit.\n")

    while True:
        config_path = input("Experiment config: ").strip()

        if config_path.lower() in ("exit", "quit"):
            print("Exiting Experiment Runner.")
            break

        if not config_path:
            continue

        try:
            run_experiment(config_path)

        except Exception as error:
            print(f"\nExperiment failed: {error}")


if __name__ == "__main__":
    main()

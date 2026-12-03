
import json
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as ExcelImage
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def collect_experiment_results(experiment_directory: Path):
    rows = []

    run_directories = sorted(
        path for path in experiment_directory.iterdir()
        if path.is_dir() and path.name.startswith("run_")
    )

    for run_directory in run_directories:
        parameters_path = run_directory / "parameters.json"
        metrics_path = run_directory / "metrics.json"
        image_path = run_directory / "visualization.png"

        if not parameters_path.exists() or not metrics_path.exists():
            print(f"Skipping incomplete run: {run_directory.name}")
            continue

        parameters = read_json(parameters_path)
        metrics = read_json(metrics_path)

        row = {
            "run": run_directory.name,
            **{f"parameter_{key}": value for key, value in parameters.items()},
            **{f"metric_{key}": value for key, value in metrics.items()},
            "_image_path": str(image_path) if image_path.exists() else None
        }

        rows.append(row)

    return pd.DataFrame(rows)



def export_results(experiment_directory: str | Path):
    experiment_directory = Path(experiment_directory)

    if not experiment_directory.is_dir():
        raise FileNotFoundError(experiment_directory)

    dataframe = collect_experiment_results(experiment_directory)

    if dataframe.empty:
        print("No completed experiment runs found.")
        return

    # Keep image paths separately.
    image_paths = dataframe.pop("_image_path").tolist()

    excel_path = experiment_directory / "results.xlsx"
    csv_path = experiment_directory / "results.csv"

    # Preserve the original, detailed data in CSV.
    dataframe.to_csv(csv_path, index=False)

    # Convert multiple parameter/metric columns into
    # one multiline cell per category.
    def combine_entries(row, prefix):
        entries = []

        for column, value in row.items():
            if column.startswith(prefix):
                parameter_name = column[len(prefix):]
                parameter_name = parameter_name.replace("_", " ").title()

                entries.append(f"{parameter_name}: {value}")

        return "\n".join(entries)

    presentation_data = pd.DataFrame({
        "Run": dataframe["run"],
        "Parameters": dataframe.apply(
            lambda row: combine_entries(row, "parameter_"), axis=1
        ),
        "Metrics": dataframe.apply(
            lambda row: combine_entries(row, "metric_"), axis=1
        )
    })

    # Export the presentation-friendly data.
    presentation_data.to_excel(
        excel_path,
        index=False,
        sheet_name="Experiment results"
    )

    # Open the Excel workbook.
    workbook = load_workbook(excel_path)
    sheet = workbook["Experiment results"]

    # Insert an image column at the beginning.
    sheet.insert_cols(1)
    sheet.cell(row=1, column=1, value="Visualization")

    # Set column widths.
    sheet.column_dimensions["A"].width = 57
    sheet.column_dimensions["B"].width = 18
    sheet.column_dimensions["C"].width = 30
    sheet.column_dimensions["D"].width = 100

    # Format the header.
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(
            start_color="305496",
            end_color="305496",
            fill_type="solid"
        )
        cell.alignment = Alignment(
            horizontal="left",
            vertical="center",
            wrap_text=True
        )

    # Add images and format the data cells.
    for excel_row, image_path in enumerate(image_paths, start=2):

        # Format Parameters and Metrics cells.
        for column in range(2, 5):
            sheet.cell(row=excel_row, column=column).alignment = Alignment(
                horizontal="left",
                vertical="center",
                wrap_text=True
            )

        if not image_path:
            continue

        image_file = Path(image_path)

        if not image_file.exists():
            print(f"Image not found: {image_file}")
            continue

        image = ExcelImage(str(image_file))

        # Resize while preserving the original aspect ratio.
        max_width = 400
        max_height = 400

        scale = min(
            max_width / image.width,
            max_height / image.height,
            1
        )

        image.width = int(image.width * scale)
        image.height = int(image.height * scale)

        # Place the image in column A.
        image.anchor = f"A{excel_row}"
        sheet.add_image(image)

        # Make the row tall enough for the image.
        sheet.row_dimensions[excel_row].height = max(
            140,
            image.height * 0.75 + 8
        )

    # Format the worksheet.
    sheet.freeze_panes = "B2"

    # Keep filtering for Run, Parameters and Metrics.
    sheet.auto_filter.ref = f"B1:D{sheet.max_row}"

    sheet.sheet_view.showGridLines = False

    workbook.save(excel_path)

    print(f"CSV saved: {csv_path}")
    print(f"Excel saved: {excel_path}")



if __name__ == "__main__":
    export_results("experiments/results/test_experiment")

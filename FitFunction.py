from datetime import datetime

import pybdsim
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from pathlib import Path
import numpy as np
import pandas as pd

from scipy.optimize import curve_fit

#=======================================
# User Input
#=======================================

#root file name to be analysed
INPUT_FILE = "1x3_127_Combine_Hires_Histos.root"

#name of the output directory for plots and csv
OUTPUT_DIR = Path("DepthDosePlots")

#name of the single 3D mesh, without the "-ProtonInteraction" suffix
MESH_NAME = "WaterBackMesh"

#depth represented by each 2D analysis slice
#must align with the z-bin boundaries of the histogram
SLICE_THICKNESS = 1.0

#number of z bins summed around the Bragg peak for dose uniformity
#must be a positive odd number
BRAGG_PEAK_Z_BIN_COUNT = 3

#minimum mean dose shown on the CV plot, relative to the highest z-bin mean
CV_PLOT_MINIMUM_MEAN_DOSE_FRACTION = 0.01

#unit for the slice thickness and depth plots
DEPTH_UNIT = "cm"

#number of beams in each transverse direction
NUM_BEAMS_X = 3
NUM_BEAMS_Y = 3

#beam spacing in mm, assumes equal spacing in x and y
BEAM_SPACING = 3

#scaling factor for dose
DOSE_SCALE = 1e10

#width of the area used to average dose at each valley, in mm
VALLEY_AVERAGE_WIDTH = 0.5

#initial guess for the gaussian sigma, in mm
INITIAL_SIGMA = 0.21

#conversion from supported depth units to metres
#the ROOT histogram z axis is in metres
LENGTH_UNIT_TO_METRES = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "um": 1e-6,
}

_VIRIDIS = plt.get_cmap("viridis")
DOSE_CMAP = LinearSegmentedColormap.from_list(
    "dose_black_viridis",
    [
        (0.0, "black"),
        (0.02, "black"),
        (0.08, _VIRIDIS(0.05)),
        (1.0, _VIRIDIS(1.0)),
    ],
)
DOSE_COLORBAR_UPPER_PERCENTILE = 99.0
DOSE_COLORBAR_LABEL = (
    "Mean dose per contributing bin / Gy s⁻¹ "
    "(99th-percentile colour scale)"
)

#=======================================
# Fit Equation
#=======================================

def fit_function(coordinates, a, sigma):
    """
    Sum NUM_BEAMS_X * NUM_BEAMS_Y gaussians with the same amplitude and sigma

    The beam centres are fixed on a uniform grid centred on (0, 0)
    """

    #converts the coordinates to arrays and broadcasts them to the same shape
    x, y = np.broadcast_arrays(
        np.asarray(coordinates[0], dtype=float),
        np.asarray(coordinates[1], dtype=float),
    )

    #starts the result array with zeros at each coordinate
    result = np.zeros_like(x)

    #adds the gaussian from each beam to the dose at each coordinate
    for j in range(NUM_BEAMS_Y):
        for i in range(NUM_BEAMS_X):
            mux = (i - (NUM_BEAMS_X - 1) / 2) * BEAM_SPACING
            muy = (j - (NUM_BEAMS_Y - 1) / 2) * BEAM_SPACING
            result += a * np.exp(
                -0.5 * (((x - mux) / sigma) ** 2 + ((y - muy) / sigma) ** 2)
            )

    #returns a flat array for scipy curve_fit
    return result.ravel()


#=======================================
# Analysis Functions
#=======================================

def find_local_average(x_grid, y_grid, dose, centre_x, centre_y, window_width):
    #finds the average dose inside a square window around the given point
    mask = (
        (np.abs(x_grid - centre_x) <= window_width / 2)
        & (np.abs(y_grid - centre_y) <= window_width / 2)
    )

    #uses the nearest bin if the window does not contain any bin centres
    if not np.any(mask):
        distance_squared = (x_grid - centre_x) ** 2 + (y_grid - centre_y) ** 2
        index = np.unravel_index(np.argmin(distance_squared), dose.shape)
        return float(dose[index])

    #returns the average dose inside the window
    return float(np.mean(dose[mask]))


def find_metrics(x_grid, y_grid, dose, sigma):
    #stores the positions and dose averages for each peak and valley
    peak_positions = []
    peak_averages = []
    valley_positions = []
    valley_averages = []

    #finds the average dose around the centre of each beam
    for j in range(NUM_BEAMS_Y):
        for i in range(NUM_BEAMS_X):
            #gets the position of the current beam centre
            centre_x = (i - (NUM_BEAMS_X - 1) / 2) * BEAM_SPACING
            centre_y = (j - (NUM_BEAMS_Y - 1) / 2) * BEAM_SPACING
            peak_positions.append((centre_x, centre_y))

            #uses a small area around the beam centre to find its peak dose
            peak_averages.append(
                find_local_average(
                    x_grid,
                    y_grid,
                    dose,
                    centre_x=centre_x,
                    centre_y=centre_y,
                    window_width=0.1 * abs(sigma),
                )
            )

    #finds the average dose where four neighbouring beams meet
    for j in range(NUM_BEAMS_Y - 1):
        for i in range(NUM_BEAMS_X - 1):
            #gets the position halfway between each pair of neighbouring beams
            valley_x = (i - (NUM_BEAMS_X - 2) / 2) * BEAM_SPACING
            valley_y = (j - (NUM_BEAMS_Y - 2) / 2) * BEAM_SPACING
            valley_positions.append((valley_x, valley_y))

            #averages dose over a small area around the four-beam valley
            valley_averages.append(
                find_local_average(
                    x_grid,
                    y_grid,
                    dose,
                    centre_x=valley_x,
                    centre_y=valley_y,
                    window_width=VALLEY_AVERAGE_WIDTH,
                )
            )

    #converts the lists to arrays for the calculations below
    peak_positions = np.asarray(peak_positions, dtype=float)
    peak_averages = np.asarray(peak_averages)
    valley_positions = np.asarray(valley_positions, dtype=float)
    valley_averages = np.asarray(valley_averages)

    #calculates the average dose across all peaks and valleys
    mean_peak = np.mean(peak_averages)
    mean_valley = np.mean(valley_averages)

    #calculates the peak-to-valley dose ratio if the valley dose is non-zero
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        pvdr = mean_peak / mean_valley if mean_valley > 0 else np.nan

    #keeps undefined or infinite ratios out of the results
    if not np.isfinite(pvdr):
        pvdr = np.nan

    #returns the positions, averages and overall pvdr
    return {
        "peak_positions": peak_positions,
        "peak_averages": peak_averages,
        "valley_positions": valley_positions,
        "valley_averages": valley_averages,
        "mean_peak": mean_peak,
        "mean_valley": mean_valley,
        "PVDR": pvdr,
    }


def get_beam_centre_area(x_centres, y_centres):
    x_centres = np.asarray(x_centres, dtype=float)
    y_centres = np.asarray(y_centres, dtype=float)
    if x_centres.ndim != 1 or y_centres.ndim != 1:
        raise ValueError("Lateral histogram axes must be one-dimensional")
    if not np.all(np.isfinite(x_centres)) or not np.all(
        np.isfinite(y_centres)
    ):
        raise ValueError("Lateral histogram bin centres must be finite")

    beam_x_centres = (
        np.arange(NUM_BEAMS_X) - (NUM_BEAMS_X - 1) / 2
    ) * BEAM_SPACING
    beam_y_centres = (
        np.arange(NUM_BEAMS_Y) - (NUM_BEAMS_Y - 1) / 2
    ) * BEAM_SPACING
    target_x_min = float(np.min(beam_x_centres))
    target_x_max = float(np.max(beam_x_centres))
    target_y_min = float(np.min(beam_y_centres))
    target_y_max = float(np.max(beam_y_centres))
    x_in_target = (x_centres >= target_x_min) & (x_centres <= target_x_max)
    y_in_target = (y_centres >= target_y_min) & (y_centres <= target_y_max)
    if not np.any(x_in_target) or not np.any(y_in_target):
        raise ValueError("Histogram has no bin centres inside the beam-centre area")

    return (
        x_in_target,
        y_in_target,
        target_x_min,
        target_x_max,
        target_y_min,
        target_y_max,
    )


def calculate_dose_statistics(dose_plane, x_centres, y_centres):
    dose_plane = np.asarray(dose_plane, dtype=float)
    x_centres = np.asarray(x_centres, dtype=float)
    y_centres = np.asarray(y_centres, dtype=float)
    if (
        dose_plane.ndim != 2
        or dose_plane.shape != (x_centres.size, y_centres.size)
    ):
        raise ValueError("Dose plane must match its lateral histogram axes")
    x_in_target, y_in_target, *_ = get_beam_centre_area(
        x_centres, y_centres
    )
    target_dose = dose_plane[np.ix_(x_in_target, y_in_target)]
    finite_dose = target_dose[np.isfinite(target_dose)]
    if finite_dose.size:
        mean_dose = float(np.mean(finite_dose))
        dose_standard_deviation = float(np.std(finite_dose))
        coefficient_of_variation = (
            dose_standard_deviation / mean_dose
            if mean_dose > 0
            else np.nan
        )
    else:
        mean_dose = np.nan
        coefficient_of_variation = np.nan

    return {
        "mean_dose": mean_dose,
        "coefficient_of_variation": coefficient_of_variation,
    }


def filter_cv_by_mean_dose(
    coefficients_of_variation, mean_doses, minimum_mean_dose
):
    coefficients_of_variation = np.asarray(
        coefficients_of_variation, dtype=float
    )
    mean_doses = np.asarray(mean_doses, dtype=float)
    if coefficients_of_variation.shape != mean_doses.shape:
        raise ValueError("CV values and mean doses must have matching shapes")

    return np.where(
        np.isfinite(mean_doses) & (mean_doses >= minimum_mean_dose),
        coefficients_of_variation,
        np.nan,
    )


def make_shared_dose_norm(dose_maps):
    #uses a robust shared upper limit so isolated hot bins do not wash out the maps
    positive_values = []
    for dose_map in dose_maps:
        dose_values = np.asarray(dose_map, dtype=float)
        dose_values = dose_values[
            np.isfinite(dose_values) & (dose_values > 0)
        ]
        if dose_values.size:
            positive_values.append(dose_values)

    if positive_values:
        dose_max = float(
            np.percentile(
                np.concatenate(positive_values),
                DOSE_COLORBAR_UPPER_PERCENTILE,
            )
        )
    else:
        dose_max = 0.0
    if dose_max <= 0:
        dose_max = 1.0
    return Normalize(vmin=0.0, vmax=dose_max)


def rebase_depth_axis(z_centres, z_edges):
    #measures depth from the first histogram edge at the beamline
    z_centres = np.asarray(z_centres, dtype=float)
    z_edges = np.asarray(z_edges, dtype=float)
    beamline_depth = z_edges[0]
    return z_centres - beamline_depth, z_edges - beamline_depth


def add_dose_colorbar(fig, mappable, ax, dose_norm):
    ticks = np.linspace(dose_norm.vmin, dose_norm.vmax, 6)
    fig.colorbar(
        mappable,
        ax=ax,
        pad=0.1,
        label=DOSE_COLORBAR_LABEL,
        ticks=ticks,
        extend="max",
    )


def average_dose_over_bins(dose, bin_count):
    if not isinstance(bin_count, (int, np.integer)) or bin_count <= 0:
        raise ValueError("bin_count must be a positive integer")
    return np.asarray(dose, dtype=float) / bin_count


def find_bragg_peak_dose_uniformity(
    dose_volume,
    x_centres,
    y_centres,
    z_centres,
    z_bin_count=BRAGG_PEAK_Z_BIN_COUNT,
):
    #validates the dose volume and histogram axes
    dose_volume = np.asarray(dose_volume, dtype=float)
    x_centres = np.asarray(x_centres, dtype=float)
    y_centres = np.asarray(y_centres, dtype=float)
    z_centres = np.asarray(z_centres, dtype=float)
    if (
        dose_volume.ndim != 3
        or x_centres.ndim != 1
        or y_centres.ndim != 1
        or z_centres.ndim != 1
        or dose_volume.shape
        != (x_centres.size, y_centres.size, z_centres.size)
    ):
        raise ValueError("Dose volume must match its one-dimensional histogram axes")
    if not all(
        np.all(np.isfinite(axis))
        for axis in (x_centres, y_centres, z_centres)
    ):
        raise ValueError("Histogram bin centres must contain only finite values")
    if (
        not isinstance(z_bin_count, (int, np.integer))
        or z_bin_count <= 0
        or z_bin_count % 2 == 0
    ):
        raise ValueError("z_bin_count must be a positive odd integer")

    (
        x_in_target,
        y_in_target,
        target_x_min,
        target_x_max,
        target_y_min,
        target_y_max,
    ) = get_beam_centre_area(x_centres, y_centres)
    target_volume = dose_volume[x_in_target][:, y_in_target, :]

    #selects the peak depth using dose summed over the target area
    finite_dose = np.isfinite(target_volume)
    valid_depths = np.any(finite_dose, axis=(0, 1))
    if not np.any(valid_depths):
        raise ValueError("Target area must contain finite dose values")
    transverse_totals = np.sum(
        np.where(finite_dose, target_volume, 0.0), axis=(0, 1)
    )
    peak_index = int(
        np.argmax(np.where(valid_depths, transverse_totals, -np.inf))
    )

    #sums a centred z window to improve statistics at the Bragg peak
    window_size = min(z_bin_count, target_volume.shape[2])
    window_start = max(0, peak_index - window_size // 2)
    window_start = min(window_start, target_volume.shape[2] - window_size)
    window_end = window_start + window_size
    dose_window = dose_volume[:, :, window_start:window_end]
    finite_window = np.isfinite(dose_window)
    lateral_plane = np.sum(np.where(finite_window, dose_window, 0.0), axis=2)
    lateral_plane[~np.any(finite_window, axis=2)] = np.nan
    dose_statistics = calculate_dose_statistics(
        lateral_plane,
        x_centres,
        y_centres,
    )
    if not np.isfinite(dose_statistics["mean_dose"]):
        raise ValueError("Bragg peak z window has no finite dose values")

    #returns dose uniformity and the target area and depth window used
    return {
        "depth_index": peak_index,
        "depth": float(z_centres[peak_index]),
        "z_bin_start_index": window_start,
        "z_bin_end_index": window_end,
        "lateral_plane": lateral_plane,
        **dose_statistics,
        "target_x_min_mm": target_x_min,
        "target_x_max_mm": target_x_max,
        "target_y_min_mm": target_y_min,
        "target_y_max_mm": target_y_max,
    }


def make_depth_slices(z_edges, slice_thickness):
    #stops if the requested slice thickness is not positive and finite
    if not np.isfinite(slice_thickness) or slice_thickness <= 0:
        raise ValueError("SLICE_THICKNESS must be a positive finite number")

    #stops if the histogram does not have finite z-bin edges
    if len(z_edges) < 2 or not np.all(np.isfinite(z_edges)):
        raise ValueError("The histogram must have at least one finite z bin")

    #stops if z-bin edges are not in increasing depth order
    if np.any(np.diff(z_edges) <= 0):
        raise ValueError("The histogram z-bin edges must be strictly increasing")

    #allows for floating point differences when matching requested slice boundaries
    tolerance = max(abs(z_edges[-1] - z_edges[0]), 1.0) * 1e-9

    #stores the start and end bin index for each depth slice
    depth_slices = []
    first_bin = 0

    #groups adjacent z bins until the full depth of the histogram is covered
    while first_bin < len(z_edges) - 1:
        #gets the next requested boundary, including a shorter final slice if needed
        target_depth = min(
            z_edges[0] + (len(depth_slices) + 1) * slice_thickness,
            z_edges[-1],
        )

        #finds the nearest z-bin edge to the requested boundary
        boundary = int(np.argmin(np.abs(z_edges - target_depth)))

        #stops if the requested slice boundary does not match a z-bin edge
        if (
            boundary <= first_bin
            or not np.isclose(
                z_edges[boundary], target_depth, rtol=0, atol=tolerance
            )
        ):
            raise ValueError(
                "SLICE_THICKNESS must align with z-bin boundaries; "
                "choose a thickness that is an integer multiple of the z-bin width"
            )

        #stores the bins in this slice and continues from its end
        depth_slices.append((first_bin, boundary))
        first_bin = boundary

    #returns the z-bin ranges for all analysis slices
    return depth_slices


def depth_slices_through_peak(depth_slices, peak_bin_index):
    #keeps the complete slice containing the Bragg peak bin
    for slice_index, (first_bin, end_bin) in enumerate(depth_slices):
        if first_bin <= peak_bin_index < end_bin:
            return depth_slices[: slice_index + 1]

    raise ValueError("The Bragg peak bin must belong to a depth slice")


def make_unfitted_analysis(dose, x_grid, y_grid, fit_status):
    #keeps raw metrics while marking unavailable fit results as undefined
    raw_metrics = find_metrics(x_grid, y_grid, dose, INITIAL_SIGMA)
    fitted_metrics = {
        "peak_positions": raw_metrics["peak_positions"],
        "peak_averages": np.full_like(raw_metrics["peak_averages"], np.nan),
        "valley_positions": raw_metrics["valley_positions"],
        "valley_averages": np.full_like(
            raw_metrics["valley_averages"], np.nan
        ),
        "mean_peak": np.nan,
        "mean_valley": np.nan,
        "PVDR": np.nan,
    }
    return {
        "raw_metrics": raw_metrics,
        "fitted_metrics": fitted_metrics,
        "amplitude": np.nan,
        "sigma": np.nan,
        "reduced_chi_squared": np.nan,
        "fit_status": fit_status,
    }


def analyze_dose_plane(dose, errors, x_grid, y_grid):
    #keeps empty dose planes in the depth results without attempting a fit
    if np.all(np.isfinite(dose)) and not np.any(dose != 0):
        return make_unfitted_analysis(
            dose, x_grid, y_grid, fit_status="empty_dose"
        )

    #finds bins with finite, positive errors to use in the weighted fit
    finite_errors = np.isfinite(errors)
    positive_errors = finite_errors & (errors > 0)

    #keeps non-empty planes without usable errors but does not fit them
    if not np.any(positive_errors):
        return make_unfitted_analysis(
            dose, x_grid, y_grid, fit_status="no_positive_uncertainties"
        )

    #removes errors so small that they cannot be used reliably in the fit
    uncertainty_cutoff = np.finfo(float).eps * np.max(errors[positive_errors])

    #keeps only bins with finite dose and usable errors
    valid_bins = (
        np.isfinite(dose)
        & positive_errors
        & (errors > uncertainty_cutoff)
    )

    #keeps planes with too few usable bins but does not fit them
    if np.count_nonzero(valid_bins) <= 2:
        return make_unfitted_analysis(
            dose, x_grid, y_grid, fit_status="insufficient_uncertainties"
        )

    #scales the dose values to keep the fitting calculations well-conditioned
    dose_scale = float(np.max(np.abs(dose[valid_bins])))

    #keeps planes with no dose in the usable bins but does not fit them
    if dose_scale == 0:
        return make_unfitted_analysis(
            dose, x_grid, y_grid, fit_status="no_dose_in_valid_bins"
        )

    #sets the initial guesses for the shared amplitude and sigma
    initial_guess = [float(np.max(dose[valid_bins])) / dose_scale, INITIAL_SIGMA]

    #fits the dose plane with one shared amplitude and sigma
    #the dose and errors are both scaled to keep the fit stable
    scaled_parameters, _ = curve_fit(
        fit_function,
        (x_grid[valid_bins], y_grid[valid_bins]),
        dose[valid_bins] / dose_scale,
        p0=initial_guess,
        sigma=errors[valid_bins] / dose_scale,
        absolute_sigma=True,
        bounds=([0, np.finfo(float).eps], [np.inf, np.inf]),
        x_scale="jac",
        maxfev=20000,
    )

    #converts the fitted amplitude back to the original dose scale
    parameters = scaled_parameters.copy()
    parameters[0] *= dose_scale

    #calculates the metrics from the original dose plane
    raw_metrics = find_metrics(x_grid, y_grid, dose, parameters[1])

    #calculates the fitted dose values at the original grid positions
    fitted_dose = fit_function(
        (x_grid.ravel(), y_grid.ravel()), *parameters
    ).reshape(dose.shape)

    #calculates the metrics from the fitted dose plane
    fitted_metrics = find_metrics(x_grid, y_grid, fitted_dose, parameters[1])

    #calculates residuals and reduced chi-squared using the usable bins
    residuals = dose - fitted_dose
    chi_squared = np.sum((residuals[valid_bins] / errors[valid_bins]) ** 2)
    degrees_of_freedom = np.count_nonzero(valid_bins) - len(parameters)

    #returns the raw and fitted metrics with the fit parameters and quality
    return {
        "raw_metrics": raw_metrics,
        "fitted_metrics": fitted_metrics,
        "amplitude": parameters[0],
        "sigma": parameters[1],
        "reduced_chi_squared": chi_squared / degrees_of_freedom,
        "fit_status": "fitted",
    }


def make_result_row(
    analysis_type, depth_start, depth_end, analysis, dose_statistics
):
    #stores the analysis type, depth range and fit quality
    row = {
        "analysis_type": analysis_type,
        "depth_start": depth_start,
        "depth_end": depth_end,
        "depth_centre": (depth_start + depth_end) / 2,
        "fit_status": analysis["fit_status"],
        "fitted_sigma_mm": analysis["sigma"],
        "reduced_chi_squared": analysis["reduced_chi_squared"],
        "target_area_mean_dose": dose_statistics["mean_dose"],
        "target_area_coefficient_of_variation": dose_statistics[
            "coefficient_of_variation"
        ],
    }

    #stores peak and valley metrics for the raw dose and the fitted dose
    for suffix in ("raw", "fitted"):
        metrics = analysis[f"{suffix}_metrics"]
        row[f"mean_peak_{suffix}"] = metrics["mean_peak"]
        row[f"mean_valley_{suffix}"] = metrics["mean_valley"]
        row[f"PVDR_{suffix}"] = metrics["PVDR"]
        row[f"peak_positions_{suffix}"] = metrics["peak_positions"].tolist()
        row[f"peak_averages_{suffix}"] = metrics["peak_averages"].tolist()
        row[f"valley_positions_{suffix}"] = metrics["valley_positions"].tolist()
        row[f"valley_averages_{suffix}"] = metrics["valley_averages"].tolist()
    return row


def plot_analysis_slice(
    slice_number,
    depth_start,
    depth_end,
    dose,
    analysis,
    x,
    y,
    x_grid,
    y_grid,
    output_dir,
    dose_norm,
    dose_bin_count,
    coefficient_of_variation,
):
    #gets the raw and fitted metrics for the current depth slice
    raw_metrics = analysis["raw_metrics"]
    fitted_metrics = analysis["fitted_metrics"]
    dose_per_bin = average_dose_over_bins(dose, dose_bin_count)

    #makes a finer grid to show the fit as a smooth surface
    x_dense = np.linspace(x.min(), x.max(), 120)
    y_dense = np.linspace(y.min(), y.max(), 120)
    x_dense_grid, y_dense_grid = np.meshgrid(x_dense, y_dense, indexing="ij")

    #calculates the fit at each point on the finer grid
    fitted_dense = fit_function(
        (x_dense_grid.ravel(), y_dense_grid.ravel()),
        analysis["amplitude"],
        analysis["sigma"],
    ).reshape(x_dense_grid.shape) / dose_bin_count

    #sets up a 3D plot for the original dose and fitted surface
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")

    #plots the original dose with colour showing its value
    original_surface = ax.plot_surface(
        x_grid,
        y_grid,
        dose_per_bin,
        cmap=DOSE_CMAP,
        norm=dose_norm,
        alpha=0.8,
        linewidth=0,
        antialiased=True,
        label="Original BDSIM dose",
    )

    #plots the fitted gaussian surface over the original dose
    ax.plot_surface(
        x_dense_grid,
        y_dense_grid,
        fitted_dense,
        color="darkorange",
        alpha=0.5,
        linewidth=0,
        antialiased=True,
        label="Constrained Gaussian fit",
    )

    #marks the raw and fitted peak and valley averages on the plot
    for metrics, color, marker, suffix in (
        (raw_metrics, "black", "^", "raw"),
        (fitted_metrics, "red", "v", "fit"),
    ):
        #plots the peak averages at the beam centres
        ax.scatter(
            metrics["peak_positions"][:, 0],
            metrics["peak_positions"][:, 1],
            metrics["peak_averages"] / dose_bin_count,
            color=color,
            marker=marker,
            s=35,
            label=f"Peak averages ({suffix})",
        )

        #plots the valley averages where four beams meet
        ax.scatter(
            metrics["valley_positions"][:, 0],
            metrics["valley_positions"][:, 1],
            metrics["valley_averages"] / dose_bin_count,
            color=color,
            marker="x",
            s=35,
            label=f"Four-beam valley averages ({suffix})",
        )

    #adds a colour scale and fit metrics to the plot
    add_dose_colorbar(
        fig,
        original_surface,
        ax,
        dose_norm,
    )
    ax.set_title(
        f"Depth from beamline {depth_start:.4g}–{depth_end:.4g} {DEPTH_UNIT}: "
        "2D Fixed-Centre Gaussian Fit\n"
        f"Raw PVDR = {raw_metrics['PVDR']:.4g}, "
        f"Fitted PVDR = {fitted_metrics['PVDR']:.4g}\n"
        f"reduced χ² = {analysis['reduced_chi_squared']:.3g}"
    )

    #labels the position and dose axes
    ax.set_xlabel("Transverse displacement x / mm")
    ax.set_ylabel("Transverse displacement y / mm")
    ax.set_zlabel(DOSE_COLORBAR_LABEL)

    #adds the legend and grid, then saves and closes the plot
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / f"DepthSlice_{slice_number:03d}_Fit3D.pdf")
    plt.close(fig)

    #sets up a 2D plot of the original dose grid
    fig, ax = plt.subplots(figsize=(10, 8))

    #plots the original dose with colour showing its value
    dose_image = ax.pcolormesh(
        x,
        y,
        dose_per_bin.T,
        shading="auto",
        cmap=DOSE_CMAP,
        norm=dose_norm,
    )

    #plots the fitted peak positions over the original dose
    ax.scatter(
        fitted_metrics["peak_positions"][:, 0],
        fitted_metrics["peak_positions"][:, 1],
        marker="^",
        color="magenta",
        edgecolors="black",
        s=55,
        label="Fitted beam centres",
    )

    #plots the fitted four-beam valley positions over the original dose
    ax.scatter(
        fitted_metrics["valley_positions"][:, 0],
        fitted_metrics["valley_positions"][:, 1],
        marker="x",
        color="blue",
        linewidths=2,
        s=55,
        label="Fitted four-beam valleys",
    )

    #adds a colour scale and labels the position axes
    add_dose_colorbar(
        fig,
        dose_image,
        ax,
        dose_norm,
    )
    ax.set_title(
        f"Depth from beamline {depth_start:.4g}–{depth_end:.4g} {DEPTH_UNIT}: "
        "Original Dose and Fitted Points\n"
        f"Target-area coefficient of variation (σ/μ) = "
        f"{coefficient_of_variation:.4g}"
    )
    ax.set_xlabel("Transverse displacement x / mm")
    ax.set_ylabel("Transverse displacement y / mm")
    ax.set_aspect("equal", adjustable="box")

    #adds the legend and grid, then saves and closes the plot
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / f"DepthSlice_{slice_number:03d}_Dose2D.pdf")
    plt.close(fig)


def plot_bragg_peak_lateral_plane(
    x_edges, y_edges, bragg_peak, output_dir, dose_norm
):
    #plots the mean dose per z bin across the Bragg peak window
    z_bin_count = (
        bragg_peak["z_bin_end_index"] - bragg_peak["z_bin_start_index"]
    )
    dose_per_bin = average_dose_over_bins(
        bragg_peak["lateral_plane"], z_bin_count
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    dose_image = ax.pcolormesh(
        x_edges,
        y_edges,
        np.ma.masked_invalid(dose_per_bin.T),
        shading="auto",
        cmap=DOSE_CMAP,
        norm=dose_norm,
    )

    #outlines the region used for the uniformity calculation
    target_width = bragg_peak["target_x_max_mm"] - bragg_peak["target_x_min_mm"]
    target_height = bragg_peak["target_y_max_mm"] - bragg_peak["target_y_min_mm"]
    ax.add_patch(
        Rectangle(
            (bragg_peak["target_x_min_mm"], bragg_peak["target_y_min_mm"]),
            target_width,
            target_height,
            fill=False,
            edgecolor="red",
            linestyle="--",
            linewidth=2,
            label="Uniformity region",
        )
    )

    #labels and saves the Bragg peak dose map and uniformity
    add_dose_colorbar(
        fig,
        dose_image,
        ax,
        dose_norm,
    )
    ax.set_title(
        f"Bragg peak dose at {bragg_peak['depth']:.4g} {DEPTH_UNIT} "
        "from beamline, "
        f"averaged over {z_bin_count} z bins\nMean dose per z bin = "
        f"{bragg_peak['mean_dose'] / z_bin_count:.4g}; "
        f"coefficient of variation (σ/μ) = "
        f"{bragg_peak['coefficient_of_variation']:.4g}"
    )
    ax.set_xlabel("Transverse displacement x / mm")
    ax.set_ylabel("Transverse displacement y / mm")
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "Bragg_Peak_Dose_Uniformity_XY.pdf")
    plt.close(fig)


def plot_depth_projection(
    depth_edges,
    displacement_edges,
    dose_map,
    displacement,
    filename,
    title,
    dose_norm,
    summed_bin_count,
    bragg_peak_depth=None,
):
    #sets up a heatmap of dose against depth and transverse displacement
    fig, ax = plt.subplots(figsize=(12, 8))

    #plots the dose map using the physical edges of the bins
    image = ax.pcolormesh(
        depth_edges,
        displacement_edges,
        np.ma.masked_invalid(
            average_dose_over_bins(dose_map, summed_bin_count)
        ),
        shading="auto",
        cmap=DOSE_CMAP,
        norm=dose_norm,
    )

    #adds a colour scale and labels the axes
    add_dose_colorbar(fig, image, ax, dose_norm)
    ax.set_xlabel(f"Depth from beamline / {DEPTH_UNIT}")
    ax.set_ylabel(f"Transverse displacement {displacement} / mm")
    ax.set_title(title)

    #marks the Bragg peak depth on the depth projection
    if bragg_peak_depth is not None:
        ax.axvline(
            bragg_peak_depth,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=(
                f"Bragg peak depth from beamline "
                f"({bragg_peak_depth:.4g} {DEPTH_UNIT})"
            ),
        )
        ax.legend()

    #adds a grid, then saves and closes the plot
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename)
    plt.close(fig)


#=======================================
# Main Function
#=======================================

def main():
    global OUTPUT_DIR

    #stops if the selected depth unit is not supported
    if DEPTH_UNIT not in LENGTH_UNIT_TO_METRES:
        raise ValueError(
            f"DEPTH_UNIT must be one of {tuple(LENGTH_UNIT_TO_METRES)}"
        )

    #includes the beam parameters and local generation date and time in the folder name
    generation_time = datetime.now().strftime("%d_%m_%y_%H_%M_%S")
    OUTPUT_DIR = Path(
        f"DepthDosePlots_{INITIAL_SIGMA:g}_{BEAM_SPACING:g}_{generation_time}"
    )

    #creates the output directory if it does not already exist
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    #loads the data from the input ROOT file
    data = pybdsim.Data.Load(INPUT_FILE)

    #gets the 3D histograms from the data object
    histograms = data.histograms3dpy
    histogram_key = f"Event/MergedHistograms/{MESH_NAME}-ProtonInteraction"

    #gets the histogram for the single 3D mesh
    h = histograms[histogram_key]

    #gets the dose and errors for every x, y and z bin
    contents = np.asarray(h.contents, dtype=float)
    errors = np.asarray(h.errors, dtype=float)

    #stops if the histogram contents and errors are not matching 3D arrays
    if contents.ndim != 3 or errors.shape != contents.shape:
        raise ValueError(
            f"{histogram_key} must contain matching three-dimensional contents and errors"
        )

    #gets the x and y bin centres and edges and converts them from metres to millimetres
    x = np.asarray(h.xcentres, dtype=float) * 1000
    y = np.asarray(h.ycentres, dtype=float) * 1000
    x_edges = np.asarray(h.xedges, dtype=float) * 1000
    y_edges = np.asarray(h.yedges, dtype=float) * 1000

    #converts the z bin centres and edges from metres to the selected depth unit
    depth_scale = 1 / LENGTH_UNIT_TO_METRES[DEPTH_UNIT]
    z_centres = np.asarray(h.zcentres, dtype=float) * depth_scale
    z_edges = np.asarray(h.zedges, dtype=float) * depth_scale

    #stops if the dose array shape does not match the histogram axes
    if contents.shape != (len(x), len(y), len(z_centres)):
        raise ValueError(
            f"{histogram_key} contents shape does not match its x, y, and z axes"
        )

    #groups adjacent z bins into 2D analysis slices
    depth_slices = make_depth_slices(z_edges, SLICE_THICKNESS)
    z_centres, z_edges = rebase_depth_axis(z_centres, z_edges)

    #scales the dose values and errors
    dose_volume = contents * DOSE_SCALE
    error_volume = errors * DOSE_SCALE

    #finds dose uniformity and Bragg peak depth within the beam-centre area
    bragg_peak = find_bragg_peak_dose_uniformity(
        dose_volume,
        x,
        y,
        z_centres,
    )
    plot_depth_slices = depth_slices_through_peak(
        depth_slices,
        bragg_peak["depth_index"],
    )
    plot_depth_end_bin = plot_depth_slices[-1][1]
    plot_dose_volume = dose_volume[:, :, :plot_depth_end_bin]
    central_x_index = int(np.argmin(np.abs(x)))
    x_z_projection = np.sum(plot_dose_volume, axis=1)
    y_z_projection = np.sum(plot_dose_volume, axis=0)
    central_x_dose = plot_dose_volume[central_x_index, :, :]
    plot_z_edges = z_edges[: plot_depth_end_bin + 1]
    dose_norm = make_shared_dose_norm([plot_dose_volume])
    plot_bragg_peak_lateral_plane(
        x_edges,
        y_edges,
        bragg_peak,
        OUTPUT_DIR,
        dose_norm,
    )

    #makes a grid of x and y positions to match each dose plane
    x_grid, y_grid = np.meshgrid(x, y, indexing="ij")

    #stores the metrics and fit results for each individual z bin
    z_bin_analyses = []
    z_bin_coefficients_of_variation = []
    z_bin_mean_doses = []
    result_rows = []

    #fits and analyses the dose plane from each individual z bin
    for z_index, z_centre in enumerate(z_centres):
        dose_statistics = calculate_dose_statistics(
            dose_volume[:, :, z_index],
            x,
            y,
        )
        analysis = analyze_dose_plane(
            dose_volume[:, :, z_index],
            error_volume[:, :, z_index],
            x_grid,
            y_grid,
        )
        z_bin_analyses.append(analysis)
        z_bin_coefficients_of_variation.append(
            dose_statistics["coefficient_of_variation"]
        )
        z_bin_mean_doses.append(dose_statistics["mean_dose"])

        #stores the analysis metrics and physical depth range for the csv output
        result_rows.append(
            make_result_row(
                "z_bin",
                z_edges[z_index],
                z_edges[z_index + 1],
                analysis,
                dose_statistics,
            )
        )

    #stores the metrics and depth positions for each summed analysis slice
    slice_analyses = []
    slice_depth_centres = []
    slice_coefficients_of_variation = []
    slice_mean_doses_per_bin = []

    #sums the z bins in each slice before performing the 2D fit
    for slice_number, (first_bin, end_bin) in enumerate(depth_slices, start=1):
        #sums dose and combines independent uncertainties in quadrature
        dose_slice = np.sum(dose_volume[:, :, first_bin:end_bin], axis=2)
        errors_slice = np.sqrt(
            np.sum(error_volume[:, :, first_bin:end_bin] ** 2, axis=2)
        )
        depth_start = z_edges[first_bin]
        depth_end = z_edges[end_bin]

        #fits the dose summed over this slice
        analysis = analyze_dose_plane(
            dose_slice,
            errors_slice,
            x_grid,
            y_grid,
        )
        dose_statistics = calculate_dose_statistics(
            dose_slice,
            x,
            y,
        )
        slice_analyses.append(analysis)
        slice_depth_centres.append((depth_start + depth_end) / 2)
        slice_coefficients_of_variation.append(
            dose_statistics["coefficient_of_variation"]
        )
        slice_mean_doses_per_bin.append(
            dose_statistics["mean_dose"] / (end_bin - first_bin)
        )

        #stores the analysis metrics and physical depth range for the csv output
        result_rows.append(
            make_result_row(
                "summed_slice",
                depth_start,
                depth_end,
                analysis,
                dose_statistics,
            )
        )

        #saves dose surfaces only when a fit is available
        if (
            slice_number <= len(plot_depth_slices)
            and analysis["fit_status"] == "fitted"
        ):
            plot_analysis_slice(
                slice_number,
                depth_start,
                depth_end,
                dose_slice,
                analysis,
                x,
                y,
                x_grid,
                y_grid,
                OUTPUT_DIR,
                dose_norm,
                end_bin - first_bin,
                dose_statistics["coefficient_of_variation"],
            )

    #=======================================
    # Further Analysis
    #=======================================

    #averages dose over y bins for the x and depth projection
    plot_depth_projection(
        plot_z_edges,
        x_edges,
        x_z_projection,
        "x",
        "Dose_vs_Depth_and_X.pdf",
        "Dose vs Depth and x Displacement (mean over y bins)",
        dose_norm,
        dose_volume.shape[1],
        bragg_peak["depth"],
    )

    #averages dose over x bins for the y and depth projection
    plot_depth_projection(
        plot_z_edges,
        y_edges,
        y_z_projection,
        "y",
        "Dose_vs_Depth_and_Y.pdf",
        "Dose vs Depth and y Displacement (mean over x bins)",
        dose_norm,
        dose_volume.shape[0],
        bragg_peak["depth"],
    )

    #plots the dose against depth and y displacement at the x bin closest to zero
    plot_depth_projection(
        plot_z_edges,
        y_edges,
        central_x_dose,
        "y",
        "Dose_vs_Depth_and_Y_at_Central_X.pdf",
        "Dose vs Depth and y Displacement at Central x",
        dose_norm,
        1,
        bragg_peak["depth"],
    )

    #gets raw pvdr values for individual z bins and summed depth slices
    plot_z_centres = z_centres[:plot_depth_end_bin]
    plot_z_bin_analyses = z_bin_analyses[:plot_depth_end_bin]
    plot_slice_analyses = slice_analyses[: len(plot_depth_slices)]
    plot_slice_depth_centres = slice_depth_centres[: len(plot_depth_slices)]
    z_bin_pvdr = np.asarray(
        [analysis["raw_metrics"]["PVDR"] for analysis in plot_z_bin_analyses]
    )
    slice_pvdr = np.asarray(
        [analysis["raw_metrics"]["PVDR"] for analysis in plot_slice_analyses]
    )

    #plots both methods of finding pvdr against physical depth
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(
        plot_z_centres,
        np.where(z_bin_pvdr > 0, z_bin_pvdr, np.nan),
        marker="o",
        label="PVDR from individual z bins",
    )
    ax.plot(
        plot_slice_depth_centres,
        np.where(slice_pvdr > 0, slice_pvdr, np.nan),
        marker="s",
        label=(
            f"PVDR from summed depth slices "
            f"({SLICE_THICKNESS:g} {DEPTH_UNIT})"
        ),
    )

    #labels the plot and uses a logarithmic pvdr axis
    ax.set_xlabel(f"Depth from beamline / {DEPTH_UNIT}")
    ax.set_ylabel("PVDR")
    ax.set_yscale("log")
    ax.set_title("PVDR vs Depth from Beamline")
    ax.axvline(
        bragg_peak["depth"],
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Bragg peak ({bragg_peak['depth']:.4g} {DEPTH_UNIT})",
    )

    #adds the legend and grid, then saves and closes the plot
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "PVDR_vs_Depth.pdf")
    plt.close(fig)

    #plots peak and valley dose against depth for individual bins and summed slices
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(
        plot_z_centres,
        [
            analysis["raw_metrics"]["mean_peak"]
            for analysis in plot_z_bin_analyses
        ],
        marker="o",
        label="Peak dose per z bin",
    )
    ax.plot(
        plot_z_centres,
        [
            analysis["raw_metrics"]["mean_valley"]
            for analysis in plot_z_bin_analyses
        ],
        marker="s",
        label="Valley dose per z bin",
    )
    ax.plot(
        plot_slice_depth_centres,
        [
            analysis["raw_metrics"]["mean_peak"]
            for analysis in plot_slice_analyses
        ],
        marker="^",
        linestyle="--",
        label="Peak dose per summed slice",
    )
    ax.plot(
        plot_slice_depth_centres,
        [
            analysis["raw_metrics"]["mean_valley"]
            for analysis in plot_slice_analyses
        ],
        marker="v",
        linestyle="--",
        label="Valley dose per summed slice",
    )

    #labels the plot and distinguishes the peak and valley dose curves
    ax.set_xlabel(f"Depth from beamline / {DEPTH_UNIT}")
    ax.set_ylabel("Dose per second / Gy s⁻¹")
    ax.set_title("Peak and Valley Dose vs Depth from Beamline")
    ax.axvline(
        bragg_peak["depth"],
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Bragg peak ({bragg_peak['depth']:.4g} {DEPTH_UNIT})",
    )

    #adds the legend and grid, then saves and closes the plot
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "Peak_and_Valley_Dose_vs_Depth.pdf")
    plt.close(fig)

    #plots reduced chi-squared for the individual z bins and summed slices
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(
        plot_z_centres,
        [
            analysis["reduced_chi_squared"]
            for analysis in plot_z_bin_analyses
        ],
        marker="o",
        label="Individual z bins",
    )
    ax.plot(
        plot_slice_depth_centres,
        [
            analysis["reduced_chi_squared"]
            for analysis in plot_slice_analyses
        ],
        marker="s",
        label="Summed slices",
    )

    #labels the plot and sets the depth axis to the selected unit
    ax.set_xlabel(f"Depth from beamline / {DEPTH_UNIT}")
    ax.set_ylabel("Reduced χ²")
    ax.set_title("Reduced χ² vs Depth from Beamline")
    ax.axvline(
        bragg_peak["depth"],
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Bragg peak ({bragg_peak['depth']:.4g} {DEPTH_UNIT})",
    )

    #adds the legend and grid, then saves and closes the plot
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "RCS_vs_Depth.pdf")
    plt.close(fig)

    #plots target-area coefficient of variation through the sample
    finite_z_bin_means = np.asarray(
        z_bin_mean_doses[:plot_depth_end_bin],
        dtype=float,
    )
    finite_z_bin_means = finite_z_bin_means[
        np.isfinite(finite_z_bin_means) & (finite_z_bin_means > 0)
    ]
    minimum_mean_dose = (
        float(np.max(finite_z_bin_means))
        * CV_PLOT_MINIMUM_MEAN_DOSE_FRACTION
        if finite_z_bin_means.size
        else np.inf
    )
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(
        plot_z_centres,
        filter_cv_by_mean_dose(
            z_bin_coefficients_of_variation[:plot_depth_end_bin],
            z_bin_mean_doses[:plot_depth_end_bin],
            minimum_mean_dose,
        ),
        marker="o",
        label=(
            "Individual z bins "
            f"(mean dose ≥ {CV_PLOT_MINIMUM_MEAN_DOSE_FRACTION:.0%} "
            "of maximum)"
        ),
    )
    ax.plot(
        plot_slice_depth_centres,
        filter_cv_by_mean_dose(
            slice_coefficients_of_variation[: len(plot_depth_slices)],
            slice_mean_doses_per_bin[: len(plot_depth_slices)],
            minimum_mean_dose,
        ),
        marker="s",
        label=(
            "Summed depth slices "
            f"(mean dose per bin ≥ "
            f"{CV_PLOT_MINIMUM_MEAN_DOSE_FRACTION:.0%} of maximum)"
        ),
    )

    #labels the coefficient of variation and beamline-relative depth axis
    ax.set_xlabel(f"Depth from beamline / {DEPTH_UNIT}")
    ax.set_ylabel("Coefficient of variation (σ/μ)")
    ax.set_title("Dose Coefficient of Variation vs Depth from Beamline")

    #adds the legend and grid, then saves and closes the plot
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "Dose_Coefficient_of_Variation_vs_Depth.pdf")
    plt.close(fig)

    #adds the dose uniformity values at the Bragg peak depth
    window_start = bragg_peak["z_bin_start_index"]
    window_end = bragg_peak["z_bin_end_index"]
    result_rows.append(
        {
            "analysis_type": "bragg_peak_dose_uniformity",
            "depth_start": z_edges[window_start],
            "depth_end": z_edges[window_end],
            "depth_centre": bragg_peak["depth"],
            "bragg_peak_depth": bragg_peak["depth"],
            "bragg_peak_z_bin_count": window_end - window_start,
            "bragg_peak_mean_dose": bragg_peak["mean_dose"],
            "bragg_peak_coefficient_of_variation": bragg_peak[
                "coefficient_of_variation"
            ],
            "target_x_min_mm": bragg_peak["target_x_min_mm"],
            "target_x_max_mm": bragg_peak["target_x_max_mm"],
            "target_y_min_mm": bragg_peak["target_y_min_mm"],
            "target_y_max_mm": bragg_peak["target_y_max_mm"],
        }
    )

    #converts the results to a dataframe and saves them to a csv file
    pd.DataFrame(result_rows).to_csv(OUTPUT_DIR / "results.csv", index=False)


if __name__ == "__main__":
    main()

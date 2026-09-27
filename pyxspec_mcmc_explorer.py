#!/usr/bin/env python3

"""Run an adaptable PyXspec Goodman-Weare MCMC analysis from an XCM file."""

import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter
from xspec import AllChains, AllModels, Chain, Fit, Xset


def arguments():
    parser = argparse.ArgumentParser(
        description="Run an XSPEC Goodman-Weare MCMC chain from an XCM file."
    )
    parser.add_argument("xcm", type=Path, help="Input XSPEC .xcm file")
    parser.add_argument("--walkers", type=int, default=500)
    parser.add_argument("--burn", type=int, default=50_000)
    parser.add_argument("--length", type=int, default=50_000)
    parser.add_argument("--confidence", type=float, default=68.0)
    parser.add_argument("--seed", type=int, default=1_357_911)
    parser.add_argument(
        "--include-frozen",
        action="store_true",
        help="Include frozen parameters as fixed lines in the corner plot.",
    )
    parser.add_argument(
        "--exclude-statistic",
        action="store_true",
        help="Do not include reduced chi-square in the corner plot.",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing outputs."
    )
    return parser.parse_args()


def safe_stem(path):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("_")


def parameter_label(index, parameter):
    unit = str(getattr(parameter, "unit", "") or "").strip()
    label = f"{index}:{parameter.name}"
    return f"{label} ({unit})" if unit else label


def posterior_summary(values, confidence):
    tail = (100.0 - confidence) / 2.0
    q_low, q_mid, q_high = np.percentile(
        values, [tail, 50.0, 100.0 - tail]
    )
    return float(q_mid), float(q_mid - q_low), float(q_high - q_mid)


def density_levels(histogram, probabilities=(0.95, 0.68)):
    ordered = np.sort(histogram.ravel())[::-1]
    cumulative = np.cumsum(ordered)
    if cumulative[-1] <= 0:
        return []
    cumulative /= cumulative[-1]
    levels = []
    for probability in probabilities:
        position = min(np.searchsorted(cumulative, probability), len(ordered) - 1)
        levels.append(float(ordered[position]))
    return sorted(set(levels))


def padded_limits(values, fraction=0.04):
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    padding = max((maximum - minimum) * fraction, 1.0e-8)
    return minimum - padding, maximum + padding


def make_corner_plot(samples, labels, frozen, output, confidence):
    count = samples.shape[1]
    summaries = [
        posterior_summary(samples[:, index], confidence) for index in range(count)
    ]
    size = max(12, 2.65 * count)
    fig, axes = plt.subplots(count, count, figsize=(size, size))
    if count == 1:
        axes = np.asarray([[axes]])

    contour_light = "#B7DDE2"
    contour_dark = "#2A6F79"
    outline = "#173F5F"
    guide = "#D95F59"
    histogram_colour = "#84C5C6"

    for row in range(count):
        for column in range(count):
            ax = axes[row, column]
            if row < column:
                ax.axis("off")
                continue

            x_values = samples[:, column]
            y_values = samples[:, row]
            x_median = summaries[column][0]
            y_median = summaries[row][0]

            if row == column:
                median, lower, upper = summaries[column]
                if frozen[column]:
                    width = max(abs(median) * 0.08, 0.01)
                    ax.set_xlim(median - width, median + width)
                    ax.axvline(median, color=guide, linewidth=2.4)
                    title = f"{labels[column]}\n{median:.5g} (frozen)"
                else:
                    ax.hist(
                        x_values,
                        bins=40,
                        density=True,
                        histtype="stepfilled",
                        color=histogram_colour,
                        edgecolor=outline,
                        linewidth=1.6,
                        alpha=0.60,
                    )
                    for value in (median - lower, median + upper):
                        ax.axvline(
                            value, color=guide, linestyle="--", linewidth=1.3
                        )
                    ax.axvline(median, color=outline, linewidth=1.7)
                    title = (
                        f"{labels[column]}\n"
                        rf"${median:.4g}^{{+{upper:.2g}}}_{{-{lower:.2g}}}$"
                    )
                ax.set_title(title, fontsize=15, pad=10)
                ax.set_yticks([])
            elif frozen[column] or frozen[row]:
                if frozen[column]:
                    width = max(abs(x_median) * 0.08, 0.01)
                    ax.set_xlim(x_median - width, x_median + width)
                    ax.axvline(x_median, color=guide, linewidth=2.0)
                    if not frozen[row]:
                        ax.set_ylim(*padded_limits(y_values))
                if frozen[row]:
                    width = max(abs(y_median) * 0.08, 0.01)
                    ax.set_ylim(y_median - width, y_median + width)
                    ax.axhline(y_median, color=guide, linewidth=2.0)
                    if not frozen[column]:
                        ax.set_xlim(*padded_limits(x_values))
            else:
                histogram, x_edges, y_edges = np.histogram2d(
                    x_values, y_values, bins=55
                )
                histogram = gaussian_filter(histogram.T, sigma=1.1)
                x_centres = 0.5 * (x_edges[:-1] + x_edges[1:])
                y_centres = 0.5 * (y_edges[:-1] + y_edges[1:])
                levels = density_levels(histogram)
                maximum = float(np.max(histogram))
                if len(levels) >= 2 and maximum > levels[-1]:
                    ax.contourf(
                        x_centres,
                        y_centres,
                        histogram,
                        levels=[levels[0], levels[-1], maximum * 1.001],
                        colors=[contour_light, contour_dark],
                    )
                    ax.contour(
                        x_centres,
                        y_centres,
                        histogram,
                        levels=[levels[0], levels[-1]],
                        colors=outline,
                        linewidths=1.2,
                    )
                else:
                    ax.hexbin(
                        x_values,
                        y_values,
                        gridsize=45,
                        mincnt=1,
                        bins="log",
                        cmap="GnBu",
                    )
                ax.axvline(
                    x_median, color=guide, linestyle="--", linewidth=1.0
                )
                ax.axhline(
                    y_median, color=guide, linestyle="--", linewidth=1.0
                )
                ax.plot(
                    x_median,
                    y_median,
                    marker="x",
                    color="white",
                    markersize=8,
                    markeredgewidth=1.3,
                )

            if row == count - 1:
                ax.set_xlabel(labels[column], fontsize=16, labelpad=7)
            else:
                ax.set_xticklabels([])
            if column == 0 and row > 0:
                ax.set_ylabel(labels[row], fontsize=16, labelpad=7)
            elif column > 0:
                ax.set_yticklabels([])
            ax.tick_params(
                which="both",
                direction="in",
                top=True,
                right=True,
                labelsize=13,
                length=6,
                width=1.1,
            )
            ax.minorticks_on()
            for spine in ax.spines.values():
                spine.set_linewidth(1.1)

    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.075,
        top=0.95,
        wspace=0.035,
        hspace=0.035,
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def prepare_outputs(xcm):
    stem = safe_stem(xcm)
    return {
        "chain": xcm.parent / f"{stem}_mcmc_chain.fits",
        "report": xcm.parent / f"{stem}_mcmc.txt",
        "posterior": xcm.parent / f"{stem}_mcmc_posterior.png",
    }


def handle_existing_outputs(outputs, overwrite):
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not overwrite:
        names = "\n".join(str(path) for path in existing)
        raise FileExistsError(
            f"The following outputs already exist:\n{names}\n"
            "Use --overwrite to replace them."
        )
    if overwrite:
        for path in existing:
            path.unlink()


def validate_arguments(args):
    if not args.xcm.is_file():
        raise FileNotFoundError(f"XCM file not found: {args.xcm}")
    if args.walkers <= 0 or args.walkers % 2:
        raise ValueError("--walkers must be a positive even integer")
    if args.burn < 0:
        raise ValueError("--burn must be zero or positive")
    if args.length <= 0:
        raise ValueError("--length must be positive")
    if not 0 < args.confidence < 100:
        raise ValueError("--confidence must lie between 0 and 100")
    if not 1 <= args.seed <= 2_147_483_647:
        raise ValueError("--seed must lie between 1 and 2147483647")


def main():
    args = arguments()
    args.xcm = args.xcm.expanduser().resolve()
    validate_arguments(args)
    outputs = prepare_outputs(args.xcm)
    handle_existing_outputs(outputs, args.overwrite)

    os.chdir(args.xcm.parent)
    Xset.chatter = 10
    Xset.logChatter = 10
    Xset.seed = args.seed
    Xset.restore(args.xcm.name)
    Fit.perform()

    fit_statistic = float(Fit.statistic)
    degrees_of_freedom = int(Fit.dof)
    if degrees_of_freedom <= 0:
        raise RuntimeError(
            f"Invalid number of degrees of freedom: {degrees_of_freedom}"
        )

    model = AllModels(1)
    parameters = []
    free_parameters = []
    frozen_parameters = []
    for index in range(1, model.nParameters + 1):
        parameter = model(index)
        information = {
            "index": index,
            "name": parameter.name,
            "label": parameter_label(index, parameter),
            "value": float(parameter.values[0]),
            "frozen": bool(parameter.frozen),
            "link": str(parameter.link or ""),
        }
        parameters.append(information)
        if information["frozen"]:
            frozen_parameters.append(information)
        elif not information["link"]:
            free_parameters.append(information)

    if not free_parameters:
        raise RuntimeError("The loaded model has no free parameters")

    AllChains.clear()
    Chain(
        str(outputs["chain"]),
        fileType="fits",
        algorithm="gw",
        walkers=args.walkers,
        burn=args.burn,
        runLength=args.length,
        proposal="gaussian fit",
        rand=True,
    )

    with fits.open(outputs["chain"], memmap=False) as hdul:
        chain_data = hdul["CHAIN"].data.copy()
        walker_count = int(hdul["CHAIN"].header.get("NWALKERS", 0))

    if len(chain_data) != args.length:
        raise RuntimeError(
            f"Expected {args.length} retained samples; found {len(chain_data)}"
        )

    chain_fields = [
        name for name in chain_data.names if name.upper() != "FIT_STATISTIC"
    ]
    if len(chain_fields) != len(free_parameters):
        raise RuntimeError(
            "Free model parameters do not match the chain parameter columns: "
            f"{len(free_parameters)} free parameters and "
            f"{len(chain_fields)} chain columns"
        )

    free_samples = [
        np.asarray(chain_data[field], dtype=float) for field in chain_fields
    ]
    if not all(np.all(np.isfinite(values)) for values in free_samples):
        raise RuntimeError("The chain contains non-finite parameter values")

    summaries = [
        posterior_summary(values, args.confidence) for values in free_samples
    ]
    free_lookup = {
        parameter["index"]: summary
        for parameter, summary in zip(free_parameters, summaries)
    }

    with outputs["report"].open("x") as report:
        for parameter in parameters:
            prefix = f"{parameter['index']}:{parameter['name']}"
            if parameter["frozen"]:
                report.write(
                    f"{prefix}: {parameter['value']:.6g}, N/A, N/A\n"
                )
            elif parameter["link"]:
                report.write(
                    f"{prefix}: {parameter['value']:.6g}, linked, linked\n"
                )
            else:
                median, lower, upper = free_lookup[parameter["index"]]
                report.write(
                    f"{prefix}: {median:.6g}, {lower:.6g}, {upper:.6g}\n"
                )
        report.write(
            f"Reduced_chi_square: "
            f"{fit_statistic / degrees_of_freedom:.6g}\n"
        )
        report.write(f"Walkers: {walker_count}\n")
        report.write(f"Burn_in: {args.burn}\n")
        report.write(f"Retained_samples: {len(chain_data)}\n")
        report.write(f"Confidence_interval_percent: {args.confidence:g}\n")

    plot_columns = []
    plot_labels = []
    plot_frozen = []
    if args.include_frozen:
        for parameter in frozen_parameters:
            plot_columns.append(
                np.full(len(chain_data), parameter["value"], dtype=float)
            )
            plot_labels.append(parameter["label"])
            plot_frozen.append(True)

    for parameter, values in zip(free_parameters, free_samples):
        plot_columns.append(values)
        plot_labels.append(parameter["label"])
        plot_frozen.append(False)

    if not args.exclude_statistic:
        plot_columns.append(
            np.asarray(chain_data["FIT_STATISTIC"], dtype=float)
            / degrees_of_freedom
        )
        plot_labels.append(r"Reduced $\chi^2$")
        plot_frozen.append(False)

    make_corner_plot(
        np.column_stack(plot_columns),
        plot_labels,
        plot_frozen,
        outputs["posterior"],
        args.confidence,
    )

    print(f"Model: {args.xcm}")
    print(f"Free parameters: {len(free_parameters)}")
    print(f"Frozen parameters: {len(frozen_parameters)}")
    print(f"Walkers: {args.walkers}")
    print(f"Burn-in: {args.burn}")
    print(f"Retained samples: {args.length}")
    print(f"Saved chain: {outputs['chain']}")
    print(f"Saved report: {outputs['report']}")
    print(f"Saved posterior: {outputs['posterior']}")


if __name__ == "__main__":
    main()

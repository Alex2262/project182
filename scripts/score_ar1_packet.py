"""Analyze frozen GDN and Transformer responses to a matched 512-transition packet."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PREFIXES = (512, 8192)
LAGS = (0, 512, 2048, 8192)
SEEDS = (185, 186)
FAMILIES = ("original_gdn", "transformer")
NAMES = {"original_gdn": "GDN", "transformer": "Transformer"}
COLORS = {"original_gdn": "#bc561f", "transformer": "#14688d", "bayes": "#424242",
          "graft": "#774690", "memory": "#167868", "alpha": "#a07524"}
BOOTSTRAPS = 2000
DRAW_SEED = 93612070


def load(folder):
    files, reference, graft_ids = {}, None, None
    for path in sorted((folder / "raw").glob("*.npz")):
        with np.load(path, allow_pickle=False) as payload:
            if "model" not in payload.files:
                continue
            d = {k: v for k, v in payload.items()}
        model = str(d["model"].item())
        if model == "gdn":
            model = "original_gdn"
        key = (model, int(d["seed"].item()))
        if key in files or key[0] not in FAMILIES or key[1] not in SEEDS:
            raise ValueError(f"Unexpected checkpoint {key} in {path}")
        for k, expected in (("prefixes", PREFIXES), ("lags", LAGS), ("anchor_id", np.arange(2048))):
            np.testing.assert_array_equal(d[k], expected, err_msg=f"{path}, {k}")
        for k in ("native_a", "native_b", "bayes_a", "bayes_b"):
            if d[k].shape != (2048, 2, 4) or not np.isfinite(d[k]).all():
                raise ValueError(f"{path}: malformed {k}")
            d[k] = d[k].astype(float)
        if reference is None:
            reference = (d["bayes_a"], d["bayes_b"])
        for arr, prev in zip((d["bayes_a"], d["bayes_b"]), reference):
            np.testing.assert_array_equal(arr, prev)
        if model == "original_gdn":
            ids = np.asarray(d["graft_ids"])
            if len(ids) == 0 or len(np.unique(ids)) != len(ids) or np.any((ids < 0) | (ids >= 2048)):
                raise ValueError("Invalid graft anchor IDs")
            if graft_ids is not None:
                np.testing.assert_array_equal(ids, graft_ids)
            graft_ids = ids
            for k in ("graft_b_into_a", "graft_a_into_b", "sham_a", "sham_b"):
                if d[k].shape != (len(ids), 2, 3) or not np.isfinite(d[k]).all():
                    raise ValueError(f"{path}: malformed {k}")
                d[k] = d[k].astype(float)
            for k in ("state_delta_norm", "read_delta_norm", "alpha_only_norm", "query_alignment"):
                if d[k].shape != (len(ids), 2, 2, 4, 4):
                    raise ValueError(f"{path}: malformed {k}")
                if k != "query_alignment" and not np.isfinite(d[k]).all():
                    raise ValueError(f"{path}: nonfinite {k}")
                d[k] = d[k].astype(float)
        files[key] = d
    if set(files) != {(model, seed) for model in FAMILIES for seed in SEEDS}:
        raise ValueError(f"Expected two complete seeds per architecture, found {list(files)}")
    return files


def weights(n):
    """Row zero is the observed cohort; all other rows use paired anchor resamples."""
    rng = np.random.default_rng(DRAW_SEED)
    return np.vstack([np.full((1, n), 1 / n),
                      rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS) / n])


def moments(w, *arrays):
    x = np.stack(arrays, axis=-1)
    return (w @ x.reshape(len(x), -1)).reshape((len(w),) + x.shape[1:])


def divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def scores(b, y, w):
    stats = moments(w, b*b, y*b, y*y, (y-b)**2)
    bb, yb, yy, ee = np.moveaxis(stats, -1, 0)
    if np.any(bb <= 0):
        raise ValueError("Exact Bayes packet changes vanish")
    gain = yb/bb
    return dict(bayes_rms=np.sqrt(bb), model_rms=np.sqrt(yy), aligned_change=yb/np.sqrt(bb),
                gain=gain, relative_to_entry_gain=divide(gain, gain[:,:,:1]), normalized_sse=ee/bb)


def graft_scores(d, w):
    idx = d["graft_ids"]
    b = (d["bayes_b"] - d["bayes_a"])[idx, :, 1:]
    native = (d["native_b"] - d["native_a"])[idx, :, 1:]
    b_into_a = d["graft_b_into_a"] - d["sham_a"]
    a_into_b = d["graft_a_into_b"] - d["sham_b"]
    aligned = .5 * (b_into_a - a_into_b)
    asymmetry = .5 * (b_into_a + a_into_b)
    floor = .5 * ((d["sham_a"]-d["native_a"][idx, :, 1:])**2 +
                  (d["sham_b"]-d["native_b"][idx, :, 1:])**2)
    stats = moments(w, b*b, b*native, b*aligned, aligned*aligned, floor,
                    aligned*native, native*native, asymmetry*asymmetry,
                    b*b_into_a, -b*a_into_b)
    bb, bn, bg, gg, ff, gn, nn, aa, ba, ab = np.moveaxis(stats, -1, 0)
    return dict(native_gain=bn/bb, graft_gain=bg/bb, graft_rms=np.sqrt(gg),
                native_rms=np.sqrt(nn), bayes_rms=np.sqrt(bb), sham_rms=np.sqrt(ff),
                direction_asymmetry_rms=np.sqrt(aa), graft_on_native_slope=divide(gn, nn),
                recipient_a_gain=ba/bb, recipient_b_gain=ab/bb)


def trace_scores(d, w):
    # Pool squared norms across heads and both recipient orientations within each anchor.
    def pooled(x):
        return np.mean(x, axis=(2, 4))
    state = d["state_delta_norm"]**2
    read = d["read_delta_norm"]**2
    alpha = d["alpha_only_norm"]**2
    alignment = d["query_alignment"]
    if not np.isfinite(alignment[state > 0]).all():
        raise ValueError("Undefined alignment on a nonzero state contrast")
    aligned_power = state * np.nan_to_num(alignment)**2
    stats = moments(w, pooled(state), pooled(read), pooled(alpha), pooled(aligned_power))
    s, r, a, al = np.moveaxis(stats, -1, 0)
    return dict(state_survival=np.sqrt(divide(s, s[:, :, :1])),
                alpha_only_survival=np.sqrt(divide(a, a[:, :, :1])),
                read_survival=np.sqrt(divide(r, r[:, :, :1])),
                surviving_state_query_alignment=np.sqrt(divide(al, s)),
                key_transport_vs_alpha_only=np.sqrt(divide(s, a)))


def combine_seeds(rows):
    for model in sorted({key[0] for key in rows}):
        a, b = (rows[(model, seed)] for seed in SEEDS)
        rows[(model, "mean")] = {k: .5 * (v+b[k]) for k, v in a.items()}
    return rows


def bounds(x):
    if np.isnan(x).all():
        return (np.nan, np.nan)
    return tuple(np.nanquantile(x, [.025, .975]))


def tables(folder, filename, data, lags):
    output = []
    for (model, seed), metrics in data.items():
        for metric, samples in metrics.items():
            for p, prefix in enumerate(PREFIXES):
                for j, lag in enumerate(lags):
                    v = samples[:, p, j]; low, high = bounds(v[1:])
                    output.append(dict(model=model, seed=seed, prefix=prefix, lag=lag, metric=metric,
                                       estimate=v[0], low95=low, high95=high))
    with (folder / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader(); writer.writerows(output)
    return output


def draw(ax, values, color, label, marker, *, x=None):
    x = np.arange(values.shape[1]) if x is None else x
    low, high = np.nanquantile(values[1:], [.025, .975], axis=0)
    ax.fill_between(x, low, high, color=color, alpha=.13, linewidth=0)
    ax.plot(x, values[0], color=color, marker=marker, label=label, lw=2.0, ms=5)


def finish(fig, folder, name, caption, handles):
    fig.legend(*handles, ncol=len(handles[0]), loc="upper center", bbox_to_anchor=(.55,.937), frameon=False)
    fig.text(.028,.025,caption,fontsize=9,va="bottom")
    fig.tight_layout(rect=(0,.103,1,.865))
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=170, facecolor="white")
    plt.close(fig)


def base_axes(axes):
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(range(4), ["0", "512", "2,048", "8,192"])
    for ax in axes[-1]:
        ax.set_xlabel("Transitions after the packet")


def plot_native(folder, native, classical):
    fig, axes = plt.subplots(2,3,figsize=(12,7.4),sharex=True,sharey="col")
    titles = ["Bayes-aligned forecast change", "Fraction of Bayesian change", "Gain relative to packet end"]
    for ax,title in zip(axes[0],titles):
        ax.set_title(title,fontsize=12)
    metrics = ["aligned_change", "gain", "relative_to_entry_gain"]
    for p, prefix in enumerate(PREFIXES):
        axes[p,0].set_ylabel(f"{prefix:,} prior transitions\nForecast units")
        for model, marker in zip(FAMILIES, ("o","D")):
            data = native[model,"mean"]
            for ax,metric in zip(axes[p],metrics):
                draw(ax, data[metric][:,p], COLORS[model], NAMES[model], marker)
        if classical is not None:
            for ax,metric in zip(axes[p],metrics):
                ax.plot(range(4), classical[metric][0,p], color="#886c2b", ls=":", lw=1.7,
                        label="Recency-weighted least squares")
        exact = native[FAMILIES[0],"mean"]["bayes_rms"][:,p]
        axes[p,0].plot(range(4),exact[0],color=COLORS["bayes"],ls="--",label="Bayes",lw=1.4)
        axes[p,1].axhline(1,ls="--",lw=1,color=COLORS["bayes"])
        axes[p,2].axhline(1,ls="--",lw=1,color=COLORS["bayes"])
    for row in axes:
        row[0].set_yscale("symlog",linthresh=.0001, linscale=.4)
    base_axes(axes)
    fig.suptitle("How strongly does a 512-transition evidence block affect the forecast?",fontsize=16)
    finish(fig,folder,"packet_response",
           "2,048 paired AR(1) series · Mean of two training seeds · Bands resample series jointly.\n"
           "The right panel divides each model’s gain by its gain at delay zero. At 1, its response scales with Bayes after entry.",axes[0,0].get_legend_handles_labels())


def plot_overview(folder, native, classical):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.3, 4.35))
    colors = [COLORS["original_gdn"], COLORS["transformer"], "#866d36", COLORS["bayes"]]
    series = [(NAMES[m], native[m, "mean"]) for m in FAMILIES]
    if classical is not None:
        series.append(("Discounted least squares", classical))
    series.append(("Bayes", None))
    for label, data in series:
        idx = ["GDN", "Transformer", "Discounted least squares", "Bayes"].index(label)
        marker = ("o", "D", "", "")[idx]
        style = ("-", "-", ":", "--")[idx]
        recent = native["original_gdn", "mean"]["bayes_rms"] if data is None else data["aligned_change"]
        gain = np.ones(4) if data is None else data["gain"][0, 1]
        line = dict(color=colors[idx], lw=1.9, ls=style, marker=marker, label=label)
        left.plot([0, 1], recent[0, :, 0], **line)
        right.plot(range(4), gain, **line)
        if idx < 2:
            for ax, x, values in [(left, [0, 1], recent[1:, :, 0]),
                                  (right, range(4), data["gain"][1:, 1])]:
                low, high = np.quantile(values, [.025,.975], axis=0)
                ax.fill_between(x, low, high, color=colors[idx], alpha=.12)
    left.set(title="Immediate effect of the same evidence", xlabel="Transitions before the block",
             ylabel="Bayes-aligned forecast change", xticks=[0,1], xticklabels=["512", "8,192"], ylim=(0,None))
    right.set(title="After an 8,192-transition prefix", xlabel="Identical transitions after the block",
              ylabel="Response relative to Bayes", xticks=range(4), xticklabels=["0","512","2,048","8,192"])
    right.set_yscale("symlog",linthresh=.4)
    right.set_ylim(-.08, 15)
    right.set_yticks([0,.25,1,3,10], ["0","0.25","1","3","10"])
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    fig.legend(*left.get_legend_handles_labels(),loc="upper center",ncol=4,frameon=False,fontsize=9)
    fig.text(.07,.035,"2,048 paired series. Shading gives 95% intervals over series for the mean of two trained seeds.",fontsize=9)
    fig.subplots_adjust(top=.78,bottom=.22,left=.10,right=.98,wspace=.36)
    for extension in ("pdf","png"):
        fig.savefig(folder / f"packet_overview.{extension}",dpi=185,bbox_inches="tight")
    plt.close(fig)


def plot_grafts(folder, grafts, traces, n):
    fig, axes = plt.subplots(2,2,figsize=(10.6,7.3),sharex=True,sharey="col")
    axes[0,0].set_title("Forecast response relative to Bayes",fontsize=12)
    axes[0,1].set_title("Remaining contrast relative to packet end",fontsize=12)
    for p, prefix in enumerate(PREFIXES):
        axes[p,0].set_ylabel(f"{prefix:,} prior transitions")
        for metric, color, label, marker in (("native_gain","original_gdn","Native GDN","o"),
                                               ("graft_gain","graft","Final-layer transplant","s")):
            draw(axes[p,0],grafts["original_gdn","mean"][metric][:,p],COLORS[color],label,marker,x=np.arange(1,4))
        axes[p,0].axhline(1,color=COLORS["bayes"],ls="--",lw=1)
        for metric,color,label,marker in (("state_survival","memory","Memory","o"),
                                           ("alpha_only_survival","alpha","Forgetting gate only","s"),
                                           ("read_survival","graft","Query readout","^")):
            draw(axes[p,1], traces["original_gdn","mean"][metric][:,p], COLORS[color],label,marker)
        axes[p,1].set_yscale("symlog",linthresh=.001,linscale=.45)
    base_axes(axes)
    left = axes[0,0].get_legend_handles_labels()
    right = axes[0,1].get_legend_handles_labels()
    fig.suptitle("What survives a final-layer GDN memory transplant?",fontsize=16)
    finish(fig,folder,"packet_memory",
           f"{n:,} paired series · Both transplant directions · Means over two training seeds.\n"
           "State and readout curves are relative RMS contrasts; a surviving contrast may contain forecast-irrelevant information.",
           (left[0]+right[0],left[1]+right[1]))


def report(folder, native, grafts, traces, n, path="packet_results.md"):
    text = ["# Forecast response to an evidence packet", "",
            "Each branch starts from the same prior history and receives a different 512-transition packet. "
            "The packets share both endpoints. The subsequent observations, including all query values, are identical within each pair. "
            "The same pair of packets is evaluated after each prior length.", "",
            "![Native forecast responses](packet_response.png)", "",
            "| Prior | Delay | Bayes RMS | GDN gain | Transformer gain | GDN response error | Transformer response error |",
            "|---:|---:|---:|---:|---:|---:|---:|"]
    g, tf = (native[m,"mean"] for m in FAMILIES)
    for p, prefix in enumerate(PREFIXES):
        for j,lag in enumerate(LAGS):
            val = [g["bayes_rms"][0,p,j],g["gain"][0,p,j],tf["gain"][0,p,j],
                   g["normalized_sse"][0,p,j],tf["normalized_sse"][0,p,j]]
            text.append(f"| {prefix:,} | {lag:,} | " + " | ".join(f"{v:.4g}" for v in val)+" |")
    text.extend(["", "Each forecast difference is branch B minus branch A. If d is the exact Bayesian forecast difference and y the model difference, "
            "the gain is mean(y d)/mean(d²), the aligned change is gain × RMS(d), and response error is mean[(y−d)²]/mean[d²]. "
            "Gain one matches the Bayesian change on average along d. Zero error requires matching it on every pair. "
            "Each delay uses its own Bayesian denominator and query. The ratios can grow when the absolute Bayesian signal is small. "
            "The interval columns resample the 2,048 anchor series together across models, branch pairs, lengths and lags. They condition on the two trained seeds.", "",
            "## Does the immediate response scale with prior evidence?", "",
            "Ratios divide the Bayes-aligned forecast change after 8,192 prior transitions by the change after 512, at delay zero. "
            "The same packet and terminal observation are used in each comparison.", "",
            "| Forecaster | Long/short response | Paired 95% interval |", "|---|---:|---:|"])
    for model,key in [(None,"bayes_rms"),("original_gdn","aligned_change"),("transformer","aligned_change")]:
        s = native[model or "original_gdn","mean"][key][:,:,0]
        rat = divide(s[:,1],s[:,0]); low,high=bounds(rat[1:])
        text.append(f"| {NAMES.get(model,'Bayes')} | {rat[0]:.3g} | [{low:.3g}, {high:.3g}] |")
    text.extend(["", "To measure loss after entry, divide each seed’s delay-specific gain by its own gain at the end of the packet. "
                 "A value below one means the model’s Bayes-aligned response retained a smaller fraction of its initial gain than Bayes did. "
                 "An initially excessive gain can therefore fall toward a more accurate absolute response. Read this statistic together with the signed gain and the absolute Bayesian signal. "
                 "The later query values differ over time and match within each branch pair."])
    text.extend(["","## Final-layer memory transplant","","![GDN state and readout after transplant](packet_memory.png)","",
            f"On {n} paired series we copy only the final-layer recurrent memory from a donor branch into the recipient branch of the same checkpoint. "
            "The recipient keeps its own lower-layer states, convolution caches and continuation. "
            "We compare each graft with the recipient's own-state control and average the oppositely oriented forecast differences. "
            "Lag zero is the handoff boundary; the model has already produced its forecast there. We report transplanted forecasts after the continuation begins.", "",
            "| Prior | Delay | Native gain, same subset | Transplant gain | Transplant RMS | Sham RMS |",
            "|---:|---:|---:|---:|---:|---:|"])
    t = grafts["original_gdn","mean"]
    for p,prefix in enumerate(PREFIXES):
        for j,lag in enumerate(LAGS[1:]):
            val=[t[k][0,p,j] for k in ("native_gain","graft_gain","graft_rms","sham_rms")]
            text.append(f"| {prefix:,} | {lag:,} | "+" | ".join(f"{v:.4g}" for v in val)+" |")
    text.extend(["", "The memory panel pools squared Frobenius or vector norms over heads, recipient orientations and series before taking square roots. "
                 "The alpha-only curve transports the initial difference under the measured forgetting gates with key overwriting disabled. "
                 "The native state and query readout curves include the key updates. Their different units are normalized separately to the packet boundary. "
                 "The self-transplant floor measures the effects of cache copying and replay. Identical repeats can still share the same BF16 rounding. "
                 "A small graft can also occur if lower layers carry the useful difference or if the donor memory is poorly matched to recipient queries. "
                 "The ratio of graft and native responses is descriptive; model nonlinearities preclude an additive attribution.", "",
                 "[Native results by seed](packet_native.csv) · [Graft results and arithmetic floor](packet_graft.csv) · [Memory transport measurements](packet_traces.csv)"])
    (folder / path).write_text("\n".join(text)+"\n")


def main(folder):
    d = load(folder)
    w = weights(2048)
    n = len(d["original_gdn",SEEDS[0]]["graft_ids"])
    wg = weights(n)
    native = combine_seeds({key:scores(data["bayes_b"]-data["bayes_a"],data["native_b"]-data["native_a"],w)
                            for key,data in d.items()})
    classical = None
    ref_file = folder / "cpu_references.npz"
    if ref_file.exists():
        with np.load(ref_file, allow_pickle=False) as ref:
            first = next(iter(d.values()))
            bd = first["bayes_b"] - first["bayes_a"]
            np.testing.assert_allclose(ref["bayes_delta"],bd,atol=1e-12,rtol=1e-10)
            classical = scores(bd,ref["ewls_delta"],w)
            tables(folder,"packet_classical.csv",{("ewls_512","fixed"):classical},LAGS)
    grafts = combine_seeds({key:graft_scores(data,wg) for key,data in d.items() if key[0] == "original_gdn"})
    traces = combine_seeds({key:trace_scores(data,wg) for key,data in d.items() if key[0] == "original_gdn"})
    tables(folder,"packet_native.csv",native,LAGS)
    tables(folder,"packet_graft.csv",grafts,LAGS[1:])
    tables(folder,"packet_traces.csv",traces,LAGS)
    plot_native(folder,native,classical)
    plot_overview(folder,native,classical)
    plot_grafts(folder,grafts,traces,n)
    report(folder,native,grafts,traces,n)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    main(parser.parse_args().folder)

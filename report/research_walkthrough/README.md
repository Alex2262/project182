# Project182 teammate walkthrough

Open `project182-research-walkthrough.html` in a browser. It is a single offline file with all 20 plots embedded; send that file directly to teammates. No server, internet connection, or companion assets are needed to view it.

The sidebar follows an 11-section narrative. Presentation mode shows one section at a time; left/right arrows navigate. Plot tabs show alternative comparisons. Click a plot or Enlarge to open it at full size. Print / save PDF expands supporting details and includes all plot tabs.

The walkthrough distinguishes historical recipes and separate cohorts from the latest canonical-cohort results. Figure provenance and hashes are in `figure_sources.json`. The three newly arranged comparison plots use the released fixed-cohort metrics; no new GPU work was performed.

Rebuild with `scripts/build_research_walkthrough.py` in an environment with NumPy and Matplotlib. File-level checks verify all embedded PNGs, anchor targets, unique IDs, absence of external dependencies, and JavaScript syntax. Canonical source reference-array hashes were rechecked. Live browser rendering was not verified because the app blocks local-file browser navigation.

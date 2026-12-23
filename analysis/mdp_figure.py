"""
Figure 09: the cascade as an MDP / Gymnasium environment.

Four panels: the agent-environment loop with what each symbol actually is
here; the state as a marking over the cascade's reactions; the action space
at one timestep, coloured by what each choice would do (the point: the
action set is the whole reaction list, most of it illegal, and nothing is
masked); and two episodes, one reaching the goal and one correctly stopping.

    PYTHONPATH=. python analysis/mdp_figure.py
"""

from __future__ import annotations

from pathlib import Path

from analysis.figstyle import (AXIS, CRIT, GOOD, GRID, INK, INK2, MUTED, S1, S3, S4, SERIOUS, SURFACE, WARN, W, H, plt, save)
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "paper_files" / "figures"

# --- the toy cascade used in panels B and C -------------------------------
# id: (x, y, label, state)   state: fired / enabled / later / cut
NODES = {
    "r0": (0.0, 1.00, "r0", "fired"),
    "r1": (1.0, 1.70, "r1", "fired"),
    "r2": (1.0, 0.55, "r2", "enabled"),
    "r3": (2.0, 1.70, "r3", "enabled"),
    "r4": (2.0, 0.55, "r4", "later"),
    "r5": (3.0, 1.15, "r5", "later"),
    "r6": (1.0, -0.60, "r6", "cut"),
    "r7": (2.0, -0.60, "r7", "cut"),
}
EDGES = [("r0", "r1"), ("r0", "r2"), ("r1", "r3"), ("r2", "r4"),
         ("r3", "r5"), ("r4", "r5"), ("r0", "r6"), ("r6", "r7")]
TARGET = "r5"

FILL = {"fired": S1, "enabled": GOOD, "later": "#ffffff", "cut": "#ffffff"}
EDGEC = {"fired": S1, "enabled": GOOD, "later": AXIS, "cut": CRIT}
TEXTC = {"fired": "#ffffff", "enabled": "#ffffff", "later": MUTED, "cut": CRIT}

# what each action does from the state drawn above
ACTIONS = [("r0", "repeat", -5), ("r1", "repeat", -5), ("r2", "fire", -1), ("r3", "fire", -1),
           ("r4", "invalid", -10), ("r5", "invalid", -10), ("r6", "invalid", -10), ("r7", "invalid", -10),
           ("STOP", "stop_wrong", -10)]
OUTC = {"fire": GOOD, "repeat": WARN, "invalid": CRIT, "stop_wrong": SERIOUS}


def box(ax, x, y, w, h, text, fc=SURFACE, ec=AXIS, tc=INK, size=10, weight="normal", r=0.06):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0.01,rounding_size={r}",
                                fc=fc, ec=ec, lw=1.3, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=tc, weight=weight, zorder=3, linespacing=1.5)


def arrow(ax, p, q, colour=AXIS, lw=1.3, rad=0.0, style="-|>", ms=9, ls="-", z=1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=colour, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z, linestyle=ls))


# --- A: the loop ----------------------------------------------------------
def panel_loop(ax):
    ax.set_title("A.  The loop", loc="left", pad=14)
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.4); ax.axis("off")

    box(ax, 5, 5.2, 6.4, 1.15, "agent:  GNN over the cascade\none Q-value per reaction node, plus STOP",
        fc="#eef4fc", ec=S1, tc=INK, size=9.5)
    box(ax, 5, 1.1, 6.4, 1.15, "environment:  CascadeEnv\nground truth from propagate(), deterministic",
        fc="#eefaf4", ec=S3, tc=INK, size=9.5)

    arrow(ax, (8.3, 4.75), (8.3, 1.6), colour=INK2, rad=-0.42, lw=1.5)
    arrow(ax, (1.7, 1.6), (1.7, 4.75), colour=INK2, rad=-0.42, lw=1.5)

    ax.text(9.95, 3.2, "action  $a_t$\n\nany reaction\nin the cascade,\nor STOP", ha="right", va="center",
            fontsize=9, color=INK2, linespacing=1.45)
    ax.text(0.05, 3.2, "state  $s_t$\n\nwhich reactions\nhave fired,\nscenario, goal", ha="left", va="center",
            fontsize=9, color=INK2, linespacing=1.45)
    ax.text(5, 3.2, "reward  $r_t$\n$-1$ fire   $-5$ repeat\n$-10$ invalid\n$+100$ goal   $\\pm10$ STOP",
            ha="center", va="center", fontsize=9, color=INK2, linespacing=1.6)

    ax.text(0.05, 0.05, "episode ends: goal fired · STOP · truncation at 3n steps",
            ha="left", va="bottom", fontsize=8.5, color=MUTED, style="italic")


# --- B: the state ---------------------------------------------------------
def panel_state(ax):
    ax.set_title("B.  The state is a marking, not a position", loc="left", pad=14)
    ax.set_xlim(-0.55, 3.95); ax.set_ylim(-1.35, 2.5); ax.axis("off")
    ax.set_aspect("equal")

    for a, b in EDGES:
        (x1, y1, _, _), (x2, y2, _, _) = NODES[a], NODES[b]
        cut = NODES[a][3] == "cut" or NODES[b][3] == "cut"
        arrow(ax, (x1 + 0.17, y1), (x2 - 0.19, y2), colour=CRIT if cut else AXIS,
              lw=1.0, ls=(0, (3, 2)) if cut else "-", ms=8)

    for k, (x, y, lab, st) in NODES.items():
        ax.add_patch(Circle((x, y), 0.17, fc=FILL[st], ec=EDGEC[st], lw=1.6, zorder=3,
                            linestyle=(0, (2, 1.6)) if st == "cut" else "-"))
        ax.text(x, y, lab, ha="center", va="center", fontsize=8.5, color=TEXTC[st], weight="bold", zorder=4)
        if k == TARGET:
            ax.add_patch(Circle((x, y), 0.265, fc="none", ec=INK, lw=1.4, zorder=3))
            ax.text(x, y + 0.42, "goal", ha="center", va="bottom", fontsize=8.5, color=INK, weight="bold")

    ax.text(2.55, 0.16, "AND: r5 needs both", ha="center", va="top", fontsize=8, color=MUTED, style="italic")

    key = [("fired", "fired", -0.45), ("enabled", "can fire now", 0.55), ("later", "not yet", 2.05),
           ("cut", "cut", 3.05)]
    for st, lab, x in key:
        ax.add_patch(Circle((x, 2.34), 0.085, fc=FILL[st], ec=EDGEC[st], lw=1.4,
                            linestyle=(0, (2, 1.6)) if st == "cut" else "-"))
        ax.text(x + 0.15, 2.34, lab, ha="left", va="center", fontsize=8.5, color=INK2)

    ax.text(1.5, -0.95, "cut by the scenario", ha="center", va="top", fontsize=8, color=CRIT, style="italic")
    ax.text(1.7, -1.33, "the agent is told the knocked-out gene, never which reactions are enabled",
            ha="center", va="bottom", fontsize=8.5, color=MUTED, style="italic")


# --- C: the action space --------------------------------------------------
def panel_actions(ax):
    ax.set_title("C.  Every action, from that state", loc="left", pad=14)
    ax.set_xlim(-0.1, 9.6); ax.set_ylim(-1.9, 2.75); ax.axis("off")

    for i, (name, outcome, r) in enumerate(ACTIONS):
        x = i * 1.04
        c = OUTC[outcome]
        legal = outcome == "fire"
        ax.add_patch(FancyBboxPatch((x, 0.55), 0.86, 0.82, boxstyle="round,pad=0.01,rounding_size=0.08",
                                    fc=c if legal else "#ffffff", ec=c, lw=1.6 if legal else 1.2, zorder=2))
        ax.text(x + 0.43, 0.96, name, ha="center", va="center", fontsize=9,
                color="#ffffff" if legal else INK2, weight="bold" if legal else "normal", zorder=3)
        ax.text(x + 0.43, 0.30, outcome, ha="center", va="top", fontsize=7.6, color=c, rotation=0)
        ax.text(x + 0.43, -0.12, f"{r:+d}", ha="center", va="top", fontsize=8.5, color=INK2)

    ax.text(0, 2.50, "action space  =  Discrete(n reactions + 1)", ha="left", va="center",
            fontsize=10, color=INK, weight="bold")
    ax.annotate("", xy=(9.3, 1.60), xytext=(0.0, 1.60),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.0))
    ax.text(4.65, 1.72, "all reactions, whatever the current frontier", ha="center", va="bottom",
            fontsize=8.5, color=MUTED)

    ax.text(0, -0.95, "2 of 9 choices are legal here — and the illegal ones are penalised, not masked:\n"
                      "the agent has to learn the enabling rule itself",
            ha="left", va="center", fontsize=9, color=INK2, linespacing=1.6)


# --- D: two episodes ------------------------------------------------------
def panel_episodes(ax):
    ax.set_title("D.  Two episodes, same graph", loc="left", pad=14)

    wt = [("r0", -1), ("r1", -1), ("r2", -1), ("r3", -1), ("r4", -1), ("r5", +99)]
    ko = [("STOP", +10)]

    cum, t = [0], 0
    for _, r in wt:
        t += r; cum.append(t)
    ax.plot(range(len(cum)), cum, "-o", color=S1, lw=1.8, ms=5, zorder=3,
            label="wild type — reach the goal")
    for i, (a, r) in enumerate(wt):
        ax.annotate(a, (i + 1, cum[i + 1]), textcoords="offset points",
                    xytext=(0, -14 if i < 5 else 9), ha="center", fontsize=8.5,
                    color=GOOD if i == 5 else INK2, weight="bold" if i == 5 else "normal")

    ax.plot([0, 1], [0, 10], "-o", color=S4, lw=1.8, ms=5, zorder=3,
            label="knockout — goal unreachable, STOP is right")
    ax.annotate("STOP", (1, 10), textcoords="offset points", xytext=(8, 2), ha="left",
                fontsize=8.5, color=S4, weight="bold")

    ax.axhline(0, color=GRID, lw=1.0, zorder=1)
    ax.set_xlabel("step"); ax.set_ylabel("cumulative reward")
    ax.set_xlim(-0.3, 6.6); ax.set_ylim(-16, 112)
    ax.set_xticks(range(0, 7))
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=8.5, bbox_to_anchor=(0.02, 0.98))

    ax.text(0.06, 0.56, "reward is delayed: five steps at $-1$\nbefore anything says it was right",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=MUTED, style="italic",
            linespacing=1.5)


def main():
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.12], height_ratios=[1.0, 0.92],
                          hspace=0.26, wspace=0.17, left=0.045, right=0.975, top=0.855, bottom=0.07)
    panel_loop(fig.add_subplot(gs[0, 0]))
    panel_state(fig.add_subplot(gs[0, 1]))
    panel_actions(fig.add_subplot(gs[1, 0]))
    panel_episodes(fig.add_subplot(gs[1, 1]))

    fig.suptitle("A cascade as a Gymnasium environment", x=0.045, y=0.972, ha="left",
                 fontsize=16, weight="bold", color=INK)
    fig.text(0.045, 0.918, "state = which reactions have fired · action = pick one reaction to fire, or STOP · "
                           "deterministic transitions from propagate()",
             ha="left", fontsize=10, color=INK2)
    save(fig, OUT, "09_mdp")


if __name__ == "__main__":
    main()

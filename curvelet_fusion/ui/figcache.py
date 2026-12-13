"""Render a Matplotlib figure once, keep its PNG bytes on the owning object, redisplay cheaply.

Streamlit re-runs the whole script on every widget interaction; rebuilding figures each time
made slider moves take seconds.  ``owner`` is any object with a ``__dict__`` (a result bundle
or a fusion result), so the cache lives exactly as long as the data it was drawn from.
"""
from __future__ import annotations

from typing import Callable

import streamlit as st
from matplotlib.figure import Figure

from viz import plots


def figure_png(owner: object, key: str, builder: Callable[[], Figure]) -> bytes:
    cache = owner.__dict__.setdefault("_fig_cache", {})
    if key not in cache:
        cache[key] = plots.fig_to_png(builder())
    return cache[key]


def show_figure(owner: object, key: str, builder: Callable[[], Figure]) -> None:
    st.image(figure_png(owner, key, builder), width="stretch")

"""Dashboard.    streamlit run src/dashboard/app.py"""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.dashboard import views
from src.optimizer.inputs import build_inputs
from src.optimizer.recommend import recommend
from src.optimizer.rules import PricingRules

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
INK, MUTED, GRID = "#191919", "#666666", "#ececec"
DEFAULT_PRODUCT = "FOODS_3_090_CA_3_validation"
ICONS = {"raise": "▲ Raise", "hold": "■ Hold", "lower": "▼ Lower"}

st.set_page_config(page_title="Dynamic Pricing Engine", layout="wide")
st.html("<style>.stMainBlockContainer {padding-top: 2.5rem}</style>")


@st.cache_data(show_spinner="Loading products...")
def load_inputs():
    table, shocks, _ = build_inputs()
    return table, shocks


@st.cache_data(show_spinner="Pricing 500 products...")
def load_recommendations(cost_ratio):
    table, shocks = load_inputs()
    return recommend(table, shocks, PricingRules(cost_ratio=cost_ratio))


@st.cache_data
def load_simulation(modified):
    """`modified` is the file time, so a new simulation is picked up."""
    return pd.read_csv(config.REPORTS_DIR / "simulation.csv")


def show(chart, height=320):
    chart = (
        chart.properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(
            gridColor=GRID, domainColor="#cccccc", tickColor="#cccccc",
            labelColor=MUTED, titleColor=MUTED, titleFontWeight="normal",
        )
        .configure_legend(labelColor=INK, title=None, orient="top")
    )
    st.altair_chart(chart, width="stretch", theme=None)


def price_axis():
    return alt.X("price:Q", title="Price ($)", scale=alt.Scale(zero=False, nice=False),
                 axis=alt.Axis(format=".2f", grid=False))


def price_markers(row):
    """Vertical rules at the current price and, if different, the new one."""
    marks = pd.DataFrame({"price": [row["current_price"]], "label": ["Now"]})
    if row["action"] != "hold":
        marks.loc[1] = [row["price"], "Recommended"]
    x = alt.X("price:Q", title="Price ($)")
    align = "right" if row["price"] < row["current_price"] else "left"
    rules = alt.Chart(marks).mark_rule(color=INK, strokeDash=[4, 3]).encode(x=x)

    def label(name, side):
        return (
            alt.Chart(marks[marks["label"] == name])
            .mark_text(align=side, dx=5 if side == "left" else -5, y=8, color=INK)
            .encode(x=x, text="label:N")
        )

    now_side = {"left": "right", "right": "left"}[align]
    return rules + label("Now", now_side) + label("Recommended", align)


def hover(data, tooltip):
    """Crosshair that snaps to the nearest price, so the line need not be hit."""
    nearest = alt.selection_point(
        fields=["price"], nearest=True, on="pointermove", empty=False
    )
    return (
        alt.Chart(data).mark_rule(color=GRAY)
        .encode(
            x="price:Q", tooltip=tooltip,
            opacity=alt.condition(nearest, alt.value(0.6), alt.value(0)),
        )
        .add_params(nearest)
    )


def profit_chart(curve, limits, row):
    left, right = curve["price"].min(), curve["price"].max()
    layers = []
    low, high = np.clip(limits, left, right)
    if low < high:
        allowed = pd.DataFrame({"start": [low], "end": [high]})
        layers.append(
            alt.Chart(allowed).mark_rect(color=GRAY, opacity=0.13)
            .encode(x=alt.X("start:Q", title="Price ($)"), x2="end:Q")
        )
    base = alt.Chart(curve).encode(x=price_axis())
    layers += [
        base.mark_area(color=BLUE, opacity=0.18).encode(
            y=alt.Y("profit_low:Q", title="Weekly profit ($)"), y2="profit_high:Q"),
        base.mark_line(color=BLUE, strokeWidth=2).encode(y="profit:Q"),
        price_markers(row),
        hover(curve, [
            alt.Tooltip("price:Q", title="Price", format="$.2f"),
            alt.Tooltip("profit:Q", title="Weekly profit", format="$,.0f"),
            alt.Tooltip("profit_low:Q", title="Low", format="$,.0f"),
            alt.Tooltip("profit_high:Q", title="High", format="$,.0f"),
            alt.Tooltip("demand:Q", title="Units per week", format=",.0f"),
        ]),
    ]
    return alt.layer(*layers)


def sales_chart(index, row):
    colors = alt.Scale(domain=["Current model", "Original model"], range=[BLUE, ORANGE])
    lines = alt.Chart(index).mark_line(strokeWidth=2).encode(
        x=price_axis(),
        y=alt.Y("sales:Q", title="Sales compared with today",
                axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
        color=alt.Color("model:N", scale=colors),
    )
    wide = index.pivot(index="price", columns="model", values="sales").reset_index()
    tooltip = [alt.Tooltip("price:Q", title="Price", format="$.2f")] + [
        alt.Tooltip(f"{name}:Q", format=".0%")
        for name in ("Current model", "Original model") if name in wide
    ]
    return lines + price_markers(row) + hover(wide, tooltip)


def product_tab(table, result, rules):
    ids = sorted(table.index, key=views.short_name)
    product_id = st.selectbox(
        "Product", ids, index=ids.index(DEFAULT_PRODUCT) if DEFAULT_PRODUCT in ids else 0,
        format_func=views.short_name, key="product",
    )
    row = result.set_index("id").loc[product_id]

    st.header(views.headline(row).replace("$", r"\$"))
    st.write(views.explain(row["reason"]))

    a, b, c, d = st.columns(4)
    changed = row["action"] != "hold"
    a.metric("Expected units per week", f"{row['expected_units']:,.0f}",
             f"{row['expected_units'] - row['baseline_units']:+,.0f}" if changed else None)
    b.metric("Expected weekly profit", f"${row['profit_expected']:,.0f}",
             f"{row['profit_expected'] - row['profit_now']:+,.0f}" if changed else None)
    c.metric("Price elasticity", f"{row['elasticity']:.2f}",
             help="A 1% higher price changes sales by about this many percent.")
    d.metric("Price changes learned from", int(row["price_changes_seen"]))

    if row["baseline_units"] <= 0:
        st.info("This product had no sales in the last 28 days, so there is no curve to show.")
        return

    curve, limits = views.product_curve(table, product_id, rules)
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Profit at each price")
        show(profit_chart(curve, limits, row))
        st.caption(
            f"Gray area: prices the rules allow. Blue band: 80% range from uncertainty "
            f"in the price response. Unit cost is assumed to be "
            f"\\${row['unit_cost']:.2f}."
        )
    with right:
        st.subheader("How sales respond to price")
        index = views.sales_index(curve, product_id, row["current_price"])
        show(sales_chart(index, row))
        st.caption(
            "The original model barely reacts to price, which is why the first "
            "optimizer raised almost everything to its limit."
        )
    with st.expander("Show the numbers"):
        st.dataframe(
            curve[["price", "demand", "profit", "profit_low", "profit_high"]].iloc[::5],
            hide_index=True,
            column_config={
                "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                "demand": st.column_config.NumberColumn("Units per week", format="%.0f"),
                "profit": st.column_config.NumberColumn("Weekly profit", format="$%.0f"),
                "profit_low": st.column_config.NumberColumn("Low", format="$%.0f"),
                "profit_high": st.column_config.NumberColumn("High", format="$%.0f"),
            },
        )


def all_products_tab(result):
    counts = result["action"].value_counts()
    for column, action in zip(st.columns(4), ("raise", "hold", "lower")):
        column.metric(ICONS[action], int(counts.get(action, 0)))

    left, right = st.columns(2)
    actions = left.multiselect("Decision", list(ICONS), format_func=ICONS.get,
                               placeholder="All decisions")
    reasons = right.multiselect("Reason", sorted(result["reason"].unique()),
                                placeholder="All reasons")
    view = result
    if actions:
        view = view[view["action"].isin(actions)]
    if reasons:
        view = view[view["reason"].isin(reasons)]

    st.write(f"{len(view)} of {len(result)} products")
    display = pd.DataFrame({
        "Product": view["id"].map(views.short_name),
        "Decision": view["action"].map(ICONS),
        "Now": view["current_price"],
        "New price": view["price"],
        "Change": view["price_change"] * 100,
        "Reason": view["reason"],
        "Elasticity": view["elasticity"],
        "Units now": view["baseline_units"],
        "Units expected": view["expected_units"],
    })
    st.dataframe(display, hide_index=True, width="stretch", height=460, column_config={
        "Now": st.column_config.NumberColumn(format="$%.2f"),
        "New price": st.column_config.NumberColumn(format="$%.2f"),
        "Change": st.column_config.NumberColumn(format="%.1f%%"),
        "Elasticity": st.column_config.NumberColumn(format="%.2f"),
        "Units now": st.column_config.NumberColumn(format="%.0f"),
        "Units expected": st.column_config.NumberColumn(format="%.0f"),
    })
    st.download_button("Download as CSV", view.to_csv(index=False),
                       "recommendations.csv", "text/csv")


def policy_bars(data, metric, title):
    low, high = min(0, data[metric].min()), max(0, data[metric].max())
    room = 0.3 * max(high - low, 0.01)  # space for the labels beside the bars
    base = alt.Chart(data).encode(
        y=alt.Y("policy:N", sort=list(data["policy"]), title=None,
                axis=alt.Axis(labelLimit=220, ticks=False, domain=False, labelColor=INK)),
        x=alt.X(f"{metric}:Q", title=title, axis=alt.Axis(format="+%", tickCount=5),
                scale=alt.Scale(domain=[
                    low - (room if low < 0 else 0), high + (room if high > 0 else 0),
                ])),
        tooltip=["policy:N", alt.Tooltip(f"{metric}:Q", title=title, format="+.1%")],
    )
    bars = base.mark_bar(size=20, cornerRadiusEnd=4).encode(
        color=alt.condition(alt.datum.policy == "Engine",
                            alt.value(BLUE), alt.value("#b8b8b8"))
    )
    text = [
        base.transform_filter(test).mark_text(align=side, dx=dx, color=INK)
        .encode(text=alt.Text(f"{metric}:Q", format="+.1%"))
        for test, side, dx in (
            (alt.datum[metric] >= 0, "left", 5), (alt.datum[metric] < 0, "right", -5),
        )
    ]
    return alt.layer(bars, *text)


def simulation_tab():
    path = config.REPORTS_DIR / "simulation.csv"
    if not path.exists():
        st.info("No simulation yet. Run `python -m src.pipeline --from simulate`.")
        return
    results = load_simulation(path.stat().st_mtime)
    st.write(
        "A simulated store, where the true customer response is known. Each policy is "
        "compared with never changing a price for a year, averaged over 1,000 markets. "
        "**These are not real store results.**"
    )
    world = st.selectbox("Scenario", results["world"].unique(), key="world")
    data = results[(results["world"] == world)
                   & ~results["policy"].isin(["Hold every price", "Engine before drift fixes"])]
    data = data.assign(policy=data["policy"].replace({
        "Original optimizer (+20%)": "Raise everything 20%",
        "Best possible": "Best possible, same limits",
    }))
    order = ["Engine", "Best possible, same limits", "Raise everything 20%",
             "Cost-plus 30% margin"]
    data = data.set_index("policy").loc[order].reset_index()

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Profit")
        show(policy_bars(data, "profit", "Change in profit"), 230)
    with right:
        st.subheader("Units sold")
        show(policy_bars(data, "sales_volume", "Change in sales volume"), 230)

    e = data.iloc[0]
    st.write(
        f"The engine beats holding prices in **{e['beats_hold']:.0%}** of simulated "
        f"markets. In 90% of markets its profit change is between "
        f"{e['profit_low']:+.1%} and {e['profit_high']:+.1%}."
    )
    st.caption("Unit costs are invented (50-85% of price). The simulation puts no cost "
               "on shoppers who leave and never return, which flatters large price rises.")


def main():
    st.title("Dynamic Pricing Engine")
    st.caption("Next week's price for 500 Walmart product-store pairs, from the public M5 dataset.")

    with st.sidebar:
        st.header("Assumption")
        cost = st.slider("Unit cost, % of usual price", 40, 85, 70, 5, key="cost")
        st.caption("M5 has no cost data, so this is a guess, and it changes the "
                   "answer. The simulation tab does not use it.")
    try:
        table, _ = load_inputs()
        result = load_recommendations(cost / 100)
    except FileNotFoundError as error:
        st.error(f"{error}")
        st.stop()

    product, everything, simulation = st.tabs(["Product", "All products", "Simulation"])
    with product:
        product_tab(table, result, PricingRules(cost_ratio=cost / 100))
    with everything:
        all_products_tab(result)
    with simulation:
        simulation_tab()


main()

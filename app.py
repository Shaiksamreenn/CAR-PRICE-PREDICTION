"""
app.py  —  Streamlit chat UI  +  Claude LLM integration
Run: streamlit run app.py

Set your API key first:
  export ANTHROPIC_API_KEY=sk-ant-...
"""

import os
import json
import streamlit as st
import anthropic
from predict import (
    predict_price, VALID_BRANDS, VALID_FUELS,
    VALID_TRANS, VALID_OWNERS, VALID_CITIES
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="wide",
)

st.title("🚗 Used Car Price Predictor")
st.caption("Powered by Linear Regression (R²=0.986) + Claude AI")

# ── Sidebar: manual form ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("📋 Enter Car Details")

    brand   = st.selectbox("Car Brand", VALID_BRANDS)
    year    = st.slider("Manufacturing Year", 2000, 2024, 2018)
    km      = st.number_input("KM Driven", min_value=0, max_value=500_000, value=50_000, step=1000)
    fuel    = st.selectbox("Fuel Type", VALID_FUELS)
    trans   = st.selectbox("Transmission", VALID_TRANS)
    owner   = st.selectbox("Owner Type", VALID_OWNERS)
    seats   = st.selectbox("Seats", [4.0, 5.0, 6.0, 7.0, 8.0], index=1)
    engine  = st.number_input("Engine CC", min_value=500, max_value=6000, value=1500, step=50)
    mileage = st.number_input("Mileage (kmpl)", min_value=5.0, max_value=50.0, value=18.0, step=0.5)
    city    = st.selectbox("Seller City", VALID_CITIES)

    if st.button("🔍 Predict Price", type="primary", use_container_width=True):
        result = predict_price(brand, year, km, fuel, trans, owner, seats, engine, mileage, "Comprehensive", city)
        st.session_state["last_prediction"] = result
        st.session_state["last_car"] = {
            "brand": brand, "year": year, "km": km, "fuel": fuel,
            "transmission": trans, "owner": owner, "city": city,
        }

    if "last_prediction" in st.session_state:
        r = st.session_state["last_prediction"]
        st.success(f"### ₹ {r['price_lakhs']} Lakhs")
        st.caption(f"Range: ₹{r['price_low_inr']:,} – ₹{r['price_high_inr']:,}")

# ── Chat area ────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I'm your car price assistant 🚗\n\n"
                "You can:\n"
                "- **Ask naturally**: *'Price of a 2019 Hyundai, 45k km, petrol, manual, first owner'*\n"
                "- **Use the sidebar** to fill details and click Predict\n"
                "- **Ask follow-ups**: *'Why is a diesel more expensive?'* or *'Compare BMW vs Mercedes resale'*"
            ),
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Claude system prompt ─────────────────────────────────────────────────────
SYSTEM_PROMPT = f"""You are a helpful car price assistant for the Indian used car market.

You have access to a machine learning model that predicts used car prices.
The model knows these brands: {VALID_BRANDS}
Fuel types: {VALID_FUELS}
Transmissions: {VALID_TRANS}
Owner types: {VALID_OWNERS}
Cities: {VALID_CITIES}

When the user describes a car, extract these details and call the predict_car_price function.
If any detail is missing, use sensible defaults (5 seats, 1500cc engine, 18 kmpl, Comprehensive insurance, Hyderabad city).
Always explain the prediction in a friendly, helpful way — mention what factors drive the price.
Format prices in Indian Rupees (₹) and Lakhs.
If the user asks a general question about car prices, resale value, or buying advice, answer helpfully.

Important: You MUST call the predict_car_price function whenever the user mentions specific car details.
Do not guess the price — always use the function.
"""

TOOLS = [
    {
        "name": "predict_car_price",
        "description": "Predicts the resale price of a used car in India using ML model.",
        "input_schema": {
            "type": "object",
            "properties": {
                "car_brand":         {"type": "string", "enum": VALID_BRANDS},
                "manufacturing_year":{"type": "integer", "minimum": 2000, "maximum": 2024},
                "km_driven":         {"type": "integer", "minimum": 0},
                "fuel_type":         {"type": "string", "enum": VALID_FUELS},
                "transmission":      {"type": "string", "enum": VALID_TRANS},
                "owner_type":        {"type": "string", "enum": VALID_OWNERS},
                "seats":             {"type": "number", "default": 5},
                "engine_cc":         {"type": "number", "default": 1500},
                "mileage_kmpl":      {"type": "number", "default": 18},
                "seller_city":       {"type": "string", "enum": VALID_CITIES, "default": "Hyderabad"},
            },
            "required": ["car_brand", "manufacturing_year", "km_driven", "fuel_type", "transmission", "owner_type"],
        },
    }
]


def run_llm_with_tools(user_message: str) -> str:
    """Calls Claude, handles tool use, returns final text response."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return "⚠️ ANTHROPIC_API_KEY not set. Please set it with: `export ANTHROPIC_API_KEY=sk-ant-...`"

    client = anthropic.Anthropic(api_key=api_key)

    # Build conversation history
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if m["role"] in ("user", "assistant")
    ]
    history.append({"role": "user", "content": user_message})

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        tools=TOOLS,
        messages=history,
    )

    # Handle tool use
    while response.stop_reason == "tool_use":
        tool_uses = [b for b in response.content if b.type == "tool_use"]
        tool_results = []

        for tool_use in tool_uses:
            if tool_use.name == "predict_car_price":
                inp = tool_use.input
                result = predict_price(
                    car_brand=inp["car_brand"],
                    manufacturing_year=inp["manufacturing_year"],
                    km_driven=inp["km_driven"],
                    fuel_type=inp["fuel_type"],
                    transmission=inp["transmission"],
                    owner_type=inp["owner_type"],
                    seats=inp.get("seats", 5),
                    engine_cc=inp.get("engine_cc", 1500),
                    mileage_kmpl=inp.get("mileage_kmpl", 18),
                    seller_city=inp.get("seller_city", "Hyderabad"),
                )
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": json.dumps(result),
                })

        # Continue conversation with tool result
        history.append({"role": "assistant", "content": response.content})
        history.append({"role": "user", "content": tool_results})

        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=history,
        )

    # Extract final text
    text_blocks = [b.text for b in response.content if hasattr(b, "text")]
    return "\n".join(text_blocks)


# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask about a car price... e.g. '2020 BMW diesel, 80k km, second owner'"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply = run_llm_with_tools(prompt)
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})

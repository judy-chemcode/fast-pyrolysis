import re
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
import streamlit as st

# 1. إعدادات الصفحة والتصميم العام
st.set_page_config(
    page_title="Fast Pyrolysis AI & LCA Suite", page_icon="🔥", layout="wide"
)

# تحسين المظهر البصري باستخدام CSS خفيف
st.markdown(
    """
    <style>
    .main-header {font-size: 2.2rem; font-weight: 700; color: #FF4B4B; margin-bottom: 0;}
    .sub-header {font-size: 1.1rem; color: #555; margin-bottom: 1.5rem;}
    .stTabs [data-baseweb="tab-list"] {gap: 10px;}
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 8px 8px 0px 0px;
        padding: 10px 20px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FF4B4B !important;
        color: white !important;
    }
    </style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="main-header">🔥 Fast Pyrolysis AI Simulator & Thermodynamic'
    " LCA Suite</p>",
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="sub-header">Interactive Machine Learning Yield Prediction,'
    " Dynamic Sensitivity Analysis & Carbon Footprint Evaluation</p>",
    unsafe_allow_html=True,
)


# 2. دالة تدريب النموذج أوتوماتيكياً من ملف الإكسيل
@st.cache_resource
def get_trained_model():
  df = pd.read_excel("Book1.xlsx")

  def clean_numeric(val):
    if pd.isna(val):
      return np.nan
    if isinstance(val, (int, float)):
      return float(val)
    nums = re.findall(r"[-+]?\d*\.\d+|\d+", str(val))
    return float(nums[0]) if nums else np.nan

  for col in [
      "Oxygen",
      "Heating Rate (C/min)",
      "Biochar Yield (%)",
      "Bio Oil Yield (%)",
  ]:
    if col in df.columns:
      df[col] = df[col].apply(clean_numeric)
  df = df.dropna()

  df["H_C_Ratio"] = df["Hydrogen"] / (df["Carbon"] + 1e-5)
  df["O_C_Ratio"] = df["Oxygen"] / (df["Carbon"] + 1e-5)
  df["Fixed_Carbon_Ratio"] = df["FC"] / (df["VM"] + 1e-5)

  X_cols = [
      "Carbon",
      "Hydrogen",
      "Nitrogen",
      "Oxygen",
      "Temperature (C )",
      "Heating Rate (C/min)",
      "Moisture (%)",
      "VM",
      "Ash",
      "FC",
      "Particle Size (mm)",
      "H_C_Ratio",
      "O_C_Ratio",
      "Fixed_Carbon_Ratio",
  ]
  X = df[X_cols]
  y = df[["Biochar Yield (%)", "Bio Oil Yield (%)"]]

  model = ExtraTreesRegressor(n_estimators=50, random_state=42, n_jobs=-1)
  model.fit(X, y)
  return model, df


try:
  model, raw_df = get_trained_model()
except Exception as e:
  st.error(
      f"Error loading data: {e}. Ensure 'Book1.xlsx' is in the repository."
  )
  st.stop()

# 3. القائمة الجانبية (Sidebar) مع قوالب جاهزة للخامات (Preset Feedstocks)
st.sidebar.header("🧪 Feedstock Presets & Parameters")

preset = st.sidebar.selectbox(
    "Quick Load Sample Biomass (اختيار خامة جاهزة):",
    [
        "Custom Input (تخصيص يدوي)",
        "Pine Wood Sawdust (نشارة خشب الصنوبر)",
        "Rice Husk (قش الأرز)",
        "Sugarcane Bagasse (مصاص القصب)",
    ],
)

# قيم افتراضية حسب الاختيار
if preset == "Pine Wood Sawdust (نشارة خشب الصنوبر)":
  def_c, def_h, def_n, def_o = 49.5, 6.2, 0.2, 44.1
  def_m, def_vm, def_ash, def_fc = 6.0, 82.0, 1.5, 16.5
elif preset == "Rice Husk (قش الأرز)":
  def_c, def_h, def_n, def_o = 38.5, 5.1, 0.6, 36.8
  def_m, def_vm, def_ash, def_fc = 8.5, 63.0, 19.0, 18.0
elif preset == "Sugarcane Bagasse (مصاص القصب)":
  def_c, def_h, def_n, def_o = 45.2, 5.8, 0.4, 44.6
  def_m, def_vm, def_ash, def_fc = 7.5, 78.0, 4.0, 18.0
else:
  def_c, def_h, def_n, def_o = 48.5, 6.5, 2.6, 42.0
  def_m, def_vm, def_ash, def_fc = 6.7, 72.7, 6.7, 14.0

with st.sidebar.expander("1. Ultimate Analysis (wt.%)", expanded=True):
  carbon = st.slider("Carbon (C %)", 20.0, 70.0, def_c)
  hydrogen = st.slider("Hydrogen (H %)", 2.0, 15.0, def_h)
  nitrogen = st.slider("Nitrogen (N %)", 0.0, 10.0, def_n)
  oxygen = st.slider("Oxygen (O %)", 20.0, 60.0, def_o)

with st.sidebar.expander("2. Proximate Analysis (wt.%)", expanded=False):
  moisture = st.slider("Moisture (%)", 0.0, 40.0, def_m)
  vm = st.slider("Volatile Matter (VM %)", 10.0, 95.0, def_vm)
  ash = st.slider("Ash (%)", 0.1, 30.0, def_ash)
  fc = st.slider("Fixed Carbon (FC %)", 0.1, 35.0, def_fc)

with st.sidebar.expander("3. Reactor Operating Conditions", expanded=True):
  temperature = st.slider("Pyrolysis Temperature (°C)", 300.0, 850.0, 520.0)
  heating_rate = st.slider("Heating Rate (°C/min)", 1.0, 100.0, 20.0)
  particle_size = st.slider("Particle Size (mm)", 0.05, 10.0, 1.0)

# دالة مساعدة لحساب التنبؤ والـ LCA لأي درجة حرارة


def simulate_point(temp_val):
  h_c = hydrogen / (carbon + 1e-5)
  o_c = oxygen / (carbon + 1e-5)
  fc_vm = fc / (vm + 1e-5)
  inp = np.array([[
      carbon,
      hydrogen,
      nitrogen,
      oxygen,
      temp_val,
      heating_rate,
      moisture,
      vm,
      ash,
      fc,
      particle_size,
      h_c,
      o_c,
      fc_vm,
  ]])
  preds = model.predict(inp)[0]
  b_char = max(0.0, min(100.0, preds[0]))
  b_oil = max(0.0, min(100.0, preds[1]))
  g_loss = max(0.0, 100.0 - (b_char + b_oil))

  # LCA Calculation
  cp, delta_h = 1.6, 2260.0
  q_th = 1.0 * cp * (temp_val - 25.0) + 1.0 * (moisture / 100.0) * delta_h
  e_proc = (q_th / 0.80 / 3600.0) * 0.45
  c_seq = 1.0 * (b_char / 100.0) * (12.0 / 44.0) * 0.75 * 0.80
  net_co2 = e_proc - c_seq
  return b_char, b_oil, g_loss, q_th, e_proc, c_seq, net_co2


# الحساب الفوري (Real-time بدون الحاجة للضغط كل مرة!)
biochar, bio_oil, gas_loss, q_thermal, e_process, c_seq, net_co2 = (
    simulate_point(temperature)
)

# 4. تقسيم الواجهة إلى 4 تبويبات (Tabs) احترافية
tab1, tab2, tab3, tab4 = st.tabs([
    "🎛️ Live Simulator & LCA",
    "📈 Dynamic Temperature Optimization",
    "⚖️ Mass & Energy Balance",
    "📚 Scientific Theory & Equations",
])

# --- TAB 1: المحاكاة الحية ---
with tab1:
  st.subheader(
      f"📊 Real-Time Product Distribution at {temperature:.0f}°C ({preset})"
  )

  c1, c2, c3, c4 = st.columns(4)
  c1.metric("🛢️ Liquid Bio-oil Yield", f"{bio_oil:.2f} wt.%")
  c2.metric("⬛ Solid Biochar Yield", f"{biochar:.2f} wt.%")
  c3.metric("💨 NCG Gas + Water", f"{gas_loss:.2f} wt.%")
  c4.metric(
      "🌱 Net Carbon Footprint",
      f"{net_co2:.3f} kg CO₂-eq",
      delta="Carbon Sink (Net Removal)" if net_co2 < 0 else "Net Emitter",
      delta_color="inverse",
  )

  st.divider()

  col_chart, col_lca = st.columns([1.2, 1])

  with col_chart:
    st.markdown("#### Product Yield Breakdown (wt.%)")
    chart_df = pd.DataFrame({
        "Product": [
            "Bio-oil (Liquid)",
            "Biochar (Solid)",
            "NCG & Losses (Gas)",
        ],
        "Yield (wt.%)": [bio_oil, biochar, gas_loss],
    }).set_index("Product")
    st.bar_chart(chart_df, color="#FF4B4B")

  with col_lca:
    st.markdown("#### 🌍 Carbon Balance Breakdown (kg CO₂-eq / kg feed)")
    lca_df = pd.DataFrame({
        "Component": [
            "Process Emissions (+)",
            "Biochar Sequestration (-)",
            "Net Footprint",
        ],
        "kg CO2-eq": [e_process, -c_seq, net_co2],
    }).set_index("Component")
    st.bar_chart(lca_df)

  # زر تحميل النتائج كملف CSV
  report_data = pd.DataFrame([{
      "Feedstock_Preset": preset,
      "Temperature_C": temperature,
      "Heating_Rate_C_min": heating_rate,
      "Moisture_wt%": moisture,
      "Bio_oil_Yield_wt%": round(bio_oil, 2),
      "Biochar_Yield_wt%": round(biochar, 2),
      "Gas_Losses_wt%": round(gas_loss, 2),
      "Thermal_Duty_kJ_kg": round(q_thermal, 2),
      "Process_Emissions_kgCO2": round(e_process, 4),
      "Carbon_Sequestration_kgCO2": round(c_seq, 4),
      "Net_Carbon_Footprint_kgCO2": round(net_co2, 4),
  }])
  st.download_button(
      label="📥 Download Simulation Report (CSV)",
      data=report_data.to_csv(index=False).encode("utf-8"),
      file_name=f"pyrolysis_simulation_{int(temperature)}C.csv",
      mime="text/csv",
  )

# --- TAB 2: التحليل الديناميكي لدرجات الحرارة ---
with tab2:
  st.subheader("📈 Dynamic Temperature Sensitivity & Optimization Curve")
  st.markdown(
      "This module automatically runs the AI model across **25 temperatures"
      " (300°C – 800°C)** for your selected feedstock to identify optimal"
      " operating windows."
  )

  temps = np.linspace(300, 800, 25)
  sim_results = []
  for t in temps:
    bc, bo, gl, _, _, _, n_co2 = simulate_point(t)
    sim_results.append({
        "Temperature (°C)": t,
        "Bio-oil (wt.%)": bo,
        "Biochar (wt.%)": bc,
        "Gas + Losses (wt.%)": gl,
        "Net CO2 Footprint (kg CO2-eq)": n_co2,
    })
  sim_df = pd.DataFrame(sim_results)

  # إيجاد درجة الحرارة المثلى للزيت الحيوي
  opt_row = sim_df.loc[sim_df["Bio-oil (wt.%)"].idxmax()]

  col_opt1, col_opt2, col_opt3 = st.columns(3)
  col_opt1.success(
      f"🎯 **Optimal Temp for Max Bio-oil:** {opt_row['Temperature (°C)']:.0f}°C"
  )
  col_opt2.info(f"🛢️ **Peak Bio-oil Yield:** {opt_row['Bio-oil (wt.%)']:.2f} wt.%")
  col_opt3.warning(
      "⬛ **Biochar at Peak Temp:**"
      f" {opt_row['Biochar (wt.%)']:.2f} wt.%"
  )

  st.markdown("#### Product Yields vs. Pyrolysis Temperature (°C)")
  st.line_chart(
      sim_df.set_index("Temperature (°C)")[
          ["Bio-oil (wt.%)", "Biochar (wt.%)", "Gas + Losses (wt.%)"]
      ]
  )

  st.markdown("#### Net Carbon Footprint Trajectory vs. Temperature (°C)")
  st.area_chart(
      sim_df.set_index("Temperature (°C)")[["Net CO2 Footprint (kg CO2-eq)"]]
  )

# --- TAB 3: اتزان الكتلة والطاقة ---
with tab3:
  st.subheader("⚖️ Reactor Mass & Thermodynamic Energy Balance (Basis: 1 kg Feed)")

  col_m, col_e = st.columns(2)
  with col_m:
    st.markdown("#### 📦 Mass Closure Verification")
    mass_table = pd.DataFrame({
        "Stream": [
            "Input: Wet Biomass Feed",
            "Output: Liquid Bio-oil",
            "Output: Solid Biochar",
            "Output: Non-Condensable Gas & Water",
            "Total Output Closure",
        ],
        "Mass (kg)": [
            1.000,
            round(bio_oil / 100, 4),
            round(biochar / 100, 4),
            round(gas_loss / 100, 4),
            round((bio_oil + biochar + gas_loss) / 100, 4),
        ],
        "Share (wt.%)": [
            100.0,
            round(bio_oil, 2),
            round(biochar, 2),
            round(gas_loss, 2),
            100.0,
        ],
    })
    st.table(mass_table)

  with col_e:
    st.markdown("#### 🔥 Thermodynamic & LCA Metrics")
    energy_table = pd.DataFrame({
        "Parameter": [
            "Sensible & Latent Heat Duty (Q_th)",
            "Electrical Equivalent (η = 80%)",
            "Process Energy Emissions (E_process)",
            "Biochar Carbon Sequestration (C_seq)",
            "Net Carbon Balance (CF_net)",
        ],
        "Value": [
            f"{q_thermal:.2f} kJ/kg",
            f"{(q_thermal / 0.80 / 3600):.4f} kWh/kg",
            f"+{e_process:.4f} kg CO₂-eq/kg",
            f"-{c_seq:.4f} kg CO₂-eq/kg",
            f"{net_co2:.4f} kg CO₂-eq/kg",
        ],
    })
    st.table(energy_table)

# --- TAB 4: المرجع العلمي والمعادلات ---
with tab4:
  st.subheader("📚 Scientific Methodology & Governing Equations")
  st.markdown("""
    ### 1. Product Classification & Industrial Importance
    * **Main Products:**
      * **Bio-oil (50–75 wt.%):** Liquid oxygenated fuel & chemical feedstock; increases energy density and enables refinery co-processing.
      * **Biochar (10–35 wt.%):** Aromatic solid carbon; drives soil fertility, water retention, heavy-metal adsorption, and long-term **carbon sequestration**.
    * **By-Products / Co-Products:**
      * **Non-Condensable Gas (NCG: CO, CO₂, CH₄, H₂):** Combusted *in situ* to supply reactor heat, achieving **thermal self-sufficiency**.
      * **Pyrolytic Water & Wood Vinegar:** Separated to maintain bio-oil heating value and valorized as biopesticides.

    ### 2. Key Governing Equations
    * **Atomic & Proximate Feature Ratios:**
      $$\\text{H/C}_{\\text{atomic}} = \\frac{m_{\\text{H}}/M_{\\text{H}}}{m_{\\text{C}}/M_{\\text{C}}}, \\quad \\text{O/C}_{\\text{atomic}} = \\frac{m_{\\text{O}}/M_{\\text{O}}}{m_{\\text{C}}/M_{\\text{C}}}, \\quad \\text{FC/VM} = \\frac{\\text{FC}}{\\text{VM}}$$
    * **Thermal Duty (Sensible + Moisture Vaporization):**
      $$Q_{\\text{th}} = m_{\\text{dry}} c_p (T_p - T_0) + m_{\\text{wet}} w_{\\text{H}_2\\text{O}} \\Delta H_{\\text{vap}}$$
    * **Net Carbon Footprint (LCA Balance):**
      $$\\text{CF}_{\\text{net}} = E_{\\text{process}} - C_{\\text{seq}}$$
    """)

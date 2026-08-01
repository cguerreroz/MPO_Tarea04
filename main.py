# =============================================
# DASHBOARD INTERACTIVO - DUALIDAD Y SENSIBILIDAD
# Modelos Prescriptivos y Optimización
# Versión: SciPy (Open Source)
# =============================================

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import linprog
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

# Configuración de la página
st.set_page_config(
    page_title="Dashboard de Optimización - MPO - G01",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================
# FUNCIONES PARA RESOLVER EL PROBLEMA CON SCIPY
# =============================================

def resolver_primal(ganancia_x, ganancia_y, horas_maquina, materia_prima):
    """
    Resuelve el problema primal usando scipy.optimize.linprog
    """
    try:
        # Coeficientes de la función objetivo (negativos porque linprog minimiza)
        c = [-ganancia_x, -ganancia_y]
        
        # Matriz de restricciones (A_ub * x <= b_ub)
        A_ub = [
            [1.5, 2],   # Horas de máquina
            [2, 1]      # Materia prima
        ]
        b_ub = [horas_maquina, materia_prima]
        
        # Límites de las variables (x >= 0)
        bounds = [(0, None), (0, None)]
        
        # Resolver usando el método simplex
        resultado = linprog(
            c, 
            A_ub=A_ub, 
            b_ub=b_ub,
            bounds=bounds,
            method='highs'  # Algoritmo más robusto
        )
        
        if resultado.success:
            # Calcular holguras
            holgura_horas = horas_maquina - (1.5 * resultado.x[0] + 2 * resultado.x[1])
            holgura_mp = materia_prima - (2 * resultado.x[0] + 1 * resultado.x[1])
            
            return {
                'status': 'Óptimo',
                'x1': resultado.x[0],
                'x2': resultado.x[1],
                'z_optimo': -resultado.fun,  # Negativo porque linprog minimiza
                'holgura_horas': holgura_horas,
                'holgura_mp': holgura_mp,
                'slack': resultado.slack,
                'success': resultado.success,
                'message': resultado.message
            }
        else:
            return {
                'status': 'No factible',
                'message': resultado.message,
                'success': False
            }
    except Exception as e:
        return {
            'status': f'Error: {str(e)}',
            'success': False
        }


def calcular_precios_sombra(ganancia_x, ganancia_y, horas_maquina, materia_prima, resultado_primal):
    """
    Calcula los precios sombra (variables duales) usando análisis de sensibilidad
    """
    if not resultado_primal['success']:
        return {'status': 'No factible', 'y1': 0, 'y2': 0, 'w_optimo': 0}
    
    try:
        # Resolver el dual directamente con linprog
        # Dual: Min W = 120*y1 + 100*y2
        # s.a. 1.5*y1 + 2*y2 >= 60
        #      2*y1 + 1*y2 >= 50
        #      y1, y2 >= 0
        
        c = [horas_maquina, materia_prima]  # Coeficientes para minimizar
        
        # Para restricciones >=, convertimos a -A*x <= -b
        A_ub = [
            [-1.5, -2],   # -1.5*y1 - 2*y2 <= -60
            [-2, -1]      # -2*y1 - 1*y2 <= -50
        ]
        b_ub = [-ganancia_x, -ganancia_y]
        
        bounds = [(0, None), (0, None)]
        
        resultado = linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=bounds,
            method='highs'
        )
        
        if resultado.success:
            # Calcular precios sombra derivando las restricciones
            # Método: perturbar ligeramente los recursos
            delta = 0.001
            
            # Perturbar horas de máquina
            res_plus = resolver_primal(ganancia_x, ganancia_y, horas_maquina + delta, materia_prima)
            res_minus = resolver_primal(ganancia_x, ganancia_y, horas_maquina - delta, materia_prima)
            if res_plus['success'] and res_minus['success']:
                precio_horas = (res_plus['z_optimo'] - res_minus['z_optimo']) / (2 * delta)
            else:
                precio_horas = resultado.x[0]  # Usar el valor del dual
            
            # Perturbar materia prima
            res_plus = resolver_primal(ganancia_x, ganancia_y, horas_maquina, materia_prima + delta)
            res_minus = resolver_primal(ganancia_x, ganancia_y, horas_maquina, materia_prima - delta)
            if res_plus['success'] and res_minus['success']:
                precio_mp = (res_plus['z_optimo'] - res_minus['z_optimo']) / (2 * delta)
            else:
                precio_mp = resultado.x[1]  # Usar el valor del dual
            
            return {
                'status': 'Óptimo',
                'y1': max(0, precio_horas),  # Asegurar no negatividad
                'y2': max(0, precio_mp),
                'w_optimo': resultado.fun,
                'success': resultado.success
            }
        else:
            return {'status': 'No factible', 'y1': 0, 'y2': 0, 'w_optimo': 0, 'success': False}
    except Exception as e:
        return {'status': f'Error: {str(e)}', 'y1': 0, 'y2': 0, 'w_optimo': 0, 'success': False}


def analisis_sensibilidad_recursos(ganancia_x, ganancia_y, horas_base, mp_base):
    """Analiza el efecto de variar los recursos disponibles"""
    resultados = []
    factores = np.arange(0.5, 1.51, 0.1)
    
    for factor in factores:
        horas = horas_base * factor
        resultado = resolver_primal(ganancia_x, ganancia_y, horas, mp_base)
        if resultado['success']:
            resultados.append({
                'factor': factor,
                'horas_maquina': horas,
                'ganancia': resultado['z_optimo'],
                'x1': resultado['x1'],
                'x2': resultado['x2']
            })
    
    return pd.DataFrame(resultados)


def analisis_sensibilidad_ganancias(ganancia_x, ganancia_y, horas_base, mp_base):
    """Analiza el efecto de variar las ganancias unitarias"""
    resultados = []
    variaciones = np.arange(0.5, 1.51, 0.1)
    
    for var in variaciones:
        gx = ganancia_x * var
        resultado = resolver_primal(gx, ganancia_y, horas_base, mp_base)
        if resultado['success']:
            resultados.append({
                'variacion': var,
                'ganancia_x': gx,
                'ganancia': resultado['z_optimo'],
                'x1': resultado['x1'],
                'x2': resultado['x2']
            })
    
    return pd.DataFrame(resultados)


def analisis_dual_sensibilidad(ganancia_x, ganancia_y, horas_base, mp_base, resultado_primal):
    """Calcula precios sombra usando método de perturbación para varios escenarios"""
    if not resultado_primal['success']:
        return None
    
    # Calcular precios sombra con el método de perturbación
    precios = calcular_precios_sombra(ganancia_x, ganancia_y, horas_base, mp_base, resultado_primal)
    
    if precios['success']:
        return {
            'y1': precios['y1'],
            'y2': precios['y2'],
            'w_optimo': precios['w_optimo']
        }
    return None


# =============================================
# FUNCIONES DE VISUALIZACIÓN
# =============================================

def graficar_region_factible(ganancia_x, ganancia_y, horas_maquina, materia_prima, resultado_primal):
    """Genera la visualización de la región factible"""
    # Crear rango de valores para x1
    x1_max = max(80, horas_maquina / 1.5)
    x1_vals = np.linspace(0, x1_max, 200)
    
    # Calcular restricciones
    y_horas = (horas_maquina - 1.5 * x1_vals) / 2
    y_mp = (materia_prima - 2 * x1_vals) / 1
    
    # Crear figura
    fig = go.Figure()
    
    # Restricción de horas de máquina
    fig.add_trace(go.Scatter(
        x=x1_vals,
        y=y_horas,
        mode='lines',
        name='Horas Máquina',
        line=dict(color='red', width=2),
        fill='tozeroy',
        fillcolor='rgba(255, 0, 0, 0.1)'
    ))
    
    # Restricción de materia prima
    fig.add_trace(go.Scatter(
        x=x1_vals,
        y=y_mp,
        mode='lines',
        name='Materia Prima',
        line=dict(color='blue', width=2),
        fill='tozeroy',
        fillcolor='rgba(0, 0, 255, 0.1)'
    ))
    
    # Líneas de isobeneficio
    if resultado_primal['success']:
        z_opt = resultado_primal['z_optimo']
        for i in range(1, 6):
            z_val = z_opt * i / 5
            y_iso = (z_val - ganancia_x * x1_vals) / ganancia_y
            # Solo mostrar líneas positivas
            y_iso = np.maximum(y_iso, 0)
            fig.add_trace(go.Scatter(
                x=x1_vals,
                y=y_iso,
                mode='lines',
                name=f'Z = ${z_val:.0f}',
                line=dict(color='gray', width=1, dash='dot'),
                opacity=0.3,
                showlegend=False
            ))
        
        # Punto óptimo
        fig.add_trace(go.Scatter(
            x=[resultado_primal['x1']],
            y=[resultado_primal['x2']],
            mode='markers',
            name=f'Solución Óptima (${resultado_primal["z_optimo"]:.2f})',
            marker=dict(size=20, color='green', symbol='star', 
                       line=dict(color='white', width=2))
        ))
    
    # Configurar layout
    fig.update_layout(
        title="Región Factible y Solución Óptima",
        xaxis_title="Producto X (unidades)",
        yaxis_title="Producto Y (unidades)",
        xaxis_range=[0, max(80, horas_maquina/1.5)],
        yaxis_range=[0, max(70, materia_prima/2)],
        hovermode="closest",
        template="plotly_white",
        height=500,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255, 255, 255, 0.8)"
        ),
        annotations=[
            dict(
                x=0.02,
                y=0.98,
                xref="paper",
                yref="paper",
                text="<b>Leyenda:</b><br>• Rojo: Horas máquina<br>• Azul: Materia prima<br>• Estrella: Óptimo",
                showarrow=False,
                font=dict(size=10),
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="gray",
                borderwidth=1
            )
        ]
    )
    
    return fig


# =============================================
# DISEÑO DEL DASHBOARD
# =============================================

# Título principal
st.title("📊 Modelos Prescriptivos y Optimización")
st.markdown("### Dualidad y Análisis de Sensibilidad - Grupo 01 ")
st.markdown("---")

# =============================================
# SIDEBAR - PARÁMETROS DEL MODELO
# =============================================

with st.sidebar:
    st.header("⚙️ Parámetros del Modelo")
    
    st.subheader("📈 Coeficientes de Ganancia")
    ganancia_x = st.slider(
        "Ganancia Producto X ($/unidad)",
        min_value=10.0,
        max_value=120.0,
        value=60.0,
        step=5.0,
        help="Contribución a la ganancia por cada unidad del Producto X"
    )
    
    ganancia_y = st.slider(
        "Ganancia Producto Y ($/unidad)",
        min_value=10.0,
        max_value=120.0,
        value=50.0,
        step=5.0,
        help="Contribución a la ganancia por cada unidad del Producto Y"
    )
    
    st.subheader("🔧 Recursos Disponibles")
    horas_maquina = st.slider(
        "Horas de Máquina (horas)",
        min_value=50.0,
        max_value=200.0,
        value=120.0,
        step=5.0,
        help="Disponibilidad total de horas de máquina"
    )
    
    materia_prima = st.slider(
        "Materia Prima (unidades)",
        min_value=40.0,
        max_value=160.0,
        value=100.0,
        step=5.0,
        help="Disponibilidad total de unidades de materia prima"
    )
    
    st.markdown("---")
    st.markdown("### 📋 Datos Técnicos")
    st.markdown(f"""
    - **Producto X**: {ganancia_x:.0f} USD/unidad  
    - **Producto Y**: {ganancia_y:.0f} USD/unidad  
    - **Horas máquina**: {horas_maquina:.0f} h  
    - **Materia prima**: {materia_prima:.0f} und  
    """)
    
    st.markdown("---")
    st.caption("💡 Desarrollado por el Grupo 01 con SciPy (Open Source)")

# =============================================
# RESOLVER MODELO
# =============================================

# Resolver primal
resultado_primal = resolver_primal(ganancia_x, ganancia_y, horas_maquina, materia_prima)

# Calcular precios sombra
if resultado_primal['success']:
    precios_sombra = calcular_precios_sombra(
        ganancia_x, ganancia_y, horas_maquina, materia_prima, resultado_primal
    )
else:
    precios_sombra = {'status': 'No factible', 'y1': 0, 'y2': 0, 'w_optimo': 0, 'success': False}

# =============================================
# MÉTRICAS PRINCIPALES
# =============================================

if resultado_primal['success']:
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "💰 Ganancia Máxima",
            f"${resultado_primal['z_optimo']:,.2f}",
            delta=f"{resultado_primal['z_optimo'] - 3600:,.2f}" if resultado_primal['success'] else None
        )
    
    with col2:
        st.metric(
            "📦 Producto X",
            f"{resultado_primal['x1']:.1f} und",
            delta=f"{(resultado_primal['x1'] - 26.67):.1f}" if resultado_primal['success'] else None
        )
    
    with col3:
        st.metric(
            "📦 Producto Y",
            f"{resultado_primal['x2']:.1f} und",
            delta=f"{(resultado_primal['x2'] - 40.0):.1f}" if resultado_primal['success'] else None
        )
    
    with col4:
        if precios_sombra['success']:
            diferencia = abs(resultado_primal['z_optimo'] - precios_sombra['w_optimo'])
            st.metric(
                "✅ Dualidad",
                "Cumplida" if diferencia < 1.0 else "⚠️ Aprox",
                delta=f"Z-W = {diferencia:.4f}"
            )
else:
    st.error(f"❌ No se encontró solución óptima. Error: {resultado_primal.get('message', 'Desconocido')}")
    st.stop()

# =============================================
# TABLA DE RESULTADOS DETALLADOS
# =============================================

st.markdown("---")
st.subheader("📋 Resultados Detallados")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 📊 Solución Primal")
    df_primal = pd.DataFrame({
        'Concepto': ['Producto X (x₁)', 'Producto Y (x₂)', 'Ganancia Total (Z*)'],
        'Valor': [
            f"{resultado_primal['x1']:.2f}",
            f"{resultado_primal['x2']:.2f}",
            f"${resultado_primal['z_optimo']:.2f}"
        ]
    })
    st.dataframe(df_primal, hide_index=True, use_container_width=True)

with col2:
    if precios_sombra['success']:
        st.markdown("#### 💰 Solución Dual (Precios Sombra)")
        df_dual = pd.DataFrame({
            'Concepto': ['Precio Hora Máquina (y₁)', 'Precio Materia Prima (y₂)', 'Costo Mínimo (W*)'],
            'Valor': [
                f"${precios_sombra['y1']:.2f}",
                f"${precios_sombra['y2']:.2f}",
                f"${precios_sombra['w_optimo']:.2f}"
            ]
        })
        st.dataframe(df_dual, hide_index=True, use_container_width=True)

# =============================================
# INTERPRETACIÓN ECONÓMICA
# =============================================

if resultado_primal['success'] and precios_sombra['success']:
    st.markdown("---")
    st.subheader("💡 Interpretación Económica de los Precios Sombra")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"""
        **🔵 Precio Sombra de Horas de Máquina (y₁ = ${precios_sombra['y1']:.2f})**
        
        Si se dispone de **1 hora adicional** de máquina, la ganancia máxima 
        aumentaría en **${precios_sombra['y1']:.2f}**.
        
        📌 *Valor marginal del recurso*
        """)
    
    with col2:
        st.info(f"""
        **🟢 Precio Sombra de Materia Prima (y₂ = ${precios_sombra['y2']:.2f})**
        
        Si se dispone de **1 unidad adicional** de materia prima, la ganancia 
        máxima aumentaría en **${precios_sombra['y2']:.2f}**.
        
        📌 *Valor marginal del recurso*
        """)
    
    # Análisis de holguras
    st.markdown("---")
    col3, col4 = st.columns(2)
    
    with col3:
        if resultado_primal['holgura_horas'] > 0.01:
            st.success(f"✅ Holgura en horas de máquina: {resultado_primal['holgura_horas']:.1f} h")
            st.caption("Este recurso no es restrictivo en la solución óptima")
        else:
            st.warning(f"⚠️ Recurso escaso: Horas de máquina agotadas")
    
    with col4:
        if resultado_primal['holgura_mp'] > 0.01:
            st.success(f"✅ Holgura en materia prima: {resultado_primal['holgura_mp']:.1f} und")
            st.caption("Este recurso no es restrictivo en la solución óptima")
        else:
            st.warning(f"⚠️ Recurso escaso: Materia prima agotada")

# =============================================
# GRÁFICOS INTERACTIVOS
# =============================================

st.markdown("---")
st.subheader("📈 Análisis de Sensibilidad Interactivo")

# Pestañas para diferentes análisis
tab1, tab2, tab3 = st.tabs(["🔧 Variación de Recursos", "💰 Variación de Ganancias", "📊 Región Factible"])

with tab1:
    st.markdown("### Efecto de variar los recursos disponibles")
    
    # Generar datos de sensibilidad
    df_sensibilidad_recursos = analisis_sensibilidad_recursos(
        ganancia_x, ganancia_y, horas_maquina, materia_prima
    )
    
    if not df_sensibilidad_recursos.empty:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Gráfico de ganancia vs factor de cambio
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(
                x=df_sensibilidad_recursos['factor'],
                y=df_sensibilidad_recursos['ganancia'],
                mode='lines+markers',
                name='Ganancia',
                line=dict(color='blue', width=3),
                marker=dict(size=8, color='darkblue')
            ))
            
            # Marcar punto base
            fig1.add_vline(x=1.0, line_dash="dash", line_color="red", 
                          annotation_text="Escenario Base")
            
            fig1.update_layout(
                title="Ganancia vs Factor de Cambio en Horas de Máquina",
                xaxis_title="Factor de cambio (1.0 = base)",
                yaxis_title="Ganancia Óptima ($)",
                hovermode="x",
                template="plotly_white",
                height=400
            )
            
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            st.markdown("#### Datos clave")
            st.dataframe(
                df_sensibilidad_recursos[['factor', 'horas_maquina', 'ganancia', 'x1', 'x2']],
                hide_index=True,
                use_container_width=True
            )
            
            # Mostrar rango de sensibilidad
            ganancia_min = df_sensibilidad_recursos['ganancia'].min()
            ganancia_max = df_sensibilidad_recursos['ganancia'].max()
            st.info(f"""
            **📊 Rango de ganancia:**
            - Mínima: ${ganancia_min:,.2f}
            - Máxima: ${ganancia_max:,.2f}
            - Rango: ${ganancia_max - ganancia_min:,.2f}
            """)

with tab2:
    st.markdown("### Efecto de variar las ganancias unitarias")
    
    # Generar datos de sensibilidad para ganancias
    df_sensibilidad_ganancias = analisis_sensibilidad_ganancias(
        ganancia_x, ganancia_y, horas_maquina, materia_prima
    )
    
    if not df_sensibilidad_ganancias.empty:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Gráfico de ganancia vs variación en ganancia X
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=df_sensibilidad_ganancias['variacion'],
                y=df_sensibilidad_ganancias['ganancia'],
                mode='lines+markers',
                name='Ganancia',
                line=dict(color='green', width=3),
                marker=dict(size=8, color='darkgreen')
            ))
            
            # Marcar punto base
            fig2.add_vline(x=1.0, line_dash="dash", line_color="red",
                          annotation_text="Base")
            
            fig2.update_layout(
                title="Ganancia vs Factor de Cambio en Ganancia del Producto X",
                xaxis_title="Factor de cambio (1.0 = base)",
                yaxis_title="Ganancia Óptima ($)",
                hovermode="x",
                template="plotly_white",
                height=400
            )
            
            st.plotly_chart(fig2, use_container_width=True)
        
        with col2:
            st.markdown("#### Datos clave")
            st.dataframe(
                df_sensibilidad_ganancias[['variacion', 'ganancia_x', 'ganancia', 'x1', 'x2']],
                hide_index=True,
                use_container_width=True
            )

with tab3:
    st.markdown("### Visualización de la Región Factible")
    
    # Generar gráfico de región factible
    fig3 = graficar_region_factible(
        ganancia_x, ganancia_y, horas_maquina, materia_prima, resultado_primal
    )
    
    st.plotly_chart(fig3, use_container_width=True)
    
    # Métricas adicionales
    if resultado_primal['success']:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Punto Óptimo", f"({resultado_primal['x1']:.1f}, {resultado_primal['x2']:.1f})")
        with col2:
            # Calcular pendiente de isobeneficio
            pendiente = -ganancia_x / ganancia_y
            st.metric("Pendiente Isobeneficio", f"{pendiente:.3f}")
        with col3:
            st.metric("Ganancia Total", f"${resultado_primal['z_optimo']:.2f}")

# =============================================
# COMPARATIVA DE ESCENARIOS
# =============================================

st.markdown("---")
st.subheader("🔄 Comparativa de Escenarios")

# Crear escenarios predefinidos
escenarios = {
    'Escenario Base': {'gx': 60, 'gy': 50, 'hm': 120, 'mp': 100},
    'Recursos +20%': {'gx': 60, 'gy': 50, 'hm': 144, 'mp': 120},
    'Recursos -20%': {'gx': 60, 'gy': 50, 'hm': 96, 'mp': 80},
    'Ganancia X +30%': {'gx': 78, 'gy': 50, 'hm': 120, 'mp': 100},
    'Ganancia Y +30%': {'gx': 60, 'gy': 65, 'hm': 120, 'mp': 100},
    'Ambos +20%': {'gx': 72, 'gy': 60, 'hm': 120, 'mp': 100}
}

resultados_escenarios = []
for nombre, params in escenarios.items():
    res = resolver_primal(params['gx'], params['gy'], params['hm'], params['mp'])
    if res['success']:
        resultados_escenarios.append({
            'Escenario': nombre,
            'Ganancia ($)': res['z_optimo'],
            'Prod X': res['x1'],
            'Prod Y': res['x2']
        })

if resultados_escenarios:
    df_escenarios = pd.DataFrame(resultados_escenarios)
    
    # Gráfico de barras comparativo
    fig4 = go.Figure(data=[
        go.Bar(
            name='Ganancia', 
            x=df_escenarios['Escenario'], 
            y=df_escenarios['Ganancia ($)'],
            marker_color='lightblue',
            text=df_escenarios['Ganancia ($)'].apply(lambda x: f'${x:,.2f}'),
            textposition='outside',
            textfont=dict(size=10)
        )
    ])
    
    fig4.update_layout(
        title="Comparación de Ganancia entre Escenarios",
        xaxis_title="Escenario",
        yaxis_title="Ganancia Óptima ($)",
        template="plotly_white",
        height=400,
        showlegend=False
    )
    
    st.plotly_chart(fig4, use_container_width=True)
    
    # Mostrar tabla de resultados
    st.dataframe(df_escenarios, hide_index=True, use_container_width=True)

# =============================================
# INFORMACIÓN DEL MODELO
# =============================================

st.markdown("---")
with st.expander("📐 Ver estructura matemática del modelo"):
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### **Problema Primal (Maximizar)**
        Max Z = {gx}·x₁ + {gy}·x₂
            s.a. 1.5·x₁ + 2·x₂ ≤ {hm}
            2·x₁ + 1·x₂ ≤ {mp}
            x₁, x₂ ≥ 0
        """.format(
        gx=ganancia_x, gy=ganancia_y, 
        hm=horas_maquina, mp=materia_prima
    ))

    with col2:
        st.markdown("""
        ### **Problema Dual (Minimizar)**
        Min W = {hm}·y₁ + {mp}·y₂
        s.a. 1.5·y₁ + 2·y₂ ≥ {gx}
        2·y₁ + 1·y₂ ≥ {gy}
        y₁, y₂ ≥ 0
        """.format(
        hm=horas_maquina, mp=materia_prima,
        gx=ganancia_x, gy=ganancia_y
    ))

st.markdown("""
### **Teorema de Dualidad Fuerte**
En el óptimo: **Z* = W***

### **Interpretación de Precios Sombra**
- **y₁**: Valor marginal de una hora adicional de máquina
- **y₂**: Valor marginal de una unidad adicional de materia prima
""")

# =============================================
# FOOTER
# =============================================

st.markdown("---")
st.caption("""
**Nota**: Este dashboard utiliza SciPy como solver de optimización (open source). 
Los resultados se actualizan en tiempo real al modificar los parámetros.
""")

# Mostrar información de la sesión
if st.sidebar.button("ℹ️ Acerca del Solver"):
    st.sidebar.markdown("""
        ### 🔧 Información Técnica

        **Solver utilizado:** SciPy `linprog`

        **Método:** `highs` (algoritmo simplex dual)

        **Características:**
        - ✅ Código abierto (sin licencia)
        - ✅ Robusto para problemas lineales
        - ✅ Soporta restricciones de desigualdad
        - ✅ Maneja holguras automáticamente

        **Limitaciones:**
        - ⚠️ Solo para problemas lineales
        - ⚠️ No tan rápido como solvers comerciales
        - ⚠️ Análisis de sensibilidad requiere perturbación numérica
        """)

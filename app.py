"""
App Web Simple - Sistema de Recomendacion
Ejecutar con: streamlit run app_simple.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(page_title="Sistema de Recomendacion", page_icon="🛒", layout="wide")


@st.cache_data
def generar_datos():
    """Genera datos de ejemplo"""
    np.random.seed(42)
    productos = ['Laptop', 'Mouse', 'Teclado', 'Monitor', 'Audifonos',
                 'Camara Web', 'USB', 'Disco Duro', 'SSD', 'RAM']
    
    data = {
        'ClienteID': np.random.randint(1, 21, 300),
        'Producto': np.random.choice(productos, 300),
        'Cantidad': np.random.randint(1, 5, 300),
        'Precio': np.random.uniform(10, 500, 300).round(2)
    }
    
    df = pd.DataFrame(data)
    df['Total'] = df['Cantidad'] * df['Precio']
    return df

@st.cache_resource
def entrenar_modelo(df):
    """Entrena el modelo de recomendacion"""
    matriz = df.pivot_table(
        index='ClienteID',
        columns='Producto',
        values='Cantidad',
        aggfunc='sum',
        fill_value=0
    )
    
    similitud = cosine_similarity(matriz)
    return matriz, similitud

def recomendar(cliente_id, matriz, similitud, n=5):
    """Genera recomendaciones"""
    if cliente_id not in matriz.index:
        return None
    
    idx = matriz.index.get_loc(cliente_id)
    similitudes = similitud[idx]
    clientes_similares = np.argsort(similitudes)[::-1][1:6]
    
    productos_comprados = matriz.loc[cliente_id]
    productos_comprados = productos_comprados[productos_comprados > 0].index.tolist()
    
    recomendaciones = {}
    for cliente_similar_idx in clientes_similares:
        cliente_similar_id = matriz.index[cliente_similar_idx]
        productos_similar = matriz.loc[cliente_similar_id]
        
        for producto in productos_similar.index:
            if producto not in productos_comprados and productos_similar[producto] > 0:
                if producto not in recomendaciones:
                    recomendaciones[producto] = 0
                recomendaciones[producto] += similitudes[cliente_similar_idx]
    
    top = sorted(recomendaciones.items(), key=lambda x: x[1], reverse=True)[:n]
    return [prod for prod, _ in top]


st.title("Sistema de Recomendacion E-commerce")
st.markdown("### Sistema simple basado en similitud de clientes")

df = generar_datos()
matriz, similitud = entrenar_modelo(df)

st.sidebar.header("Configuracion")
cliente_id = st.sidebar.selectbox("Selecciona un Cliente:", sorted(df['ClienteID'].unique()))
n_recs = st.sidebar.slider("Numero de recomendaciones:", 3, 10, 5)

# Tabs
tab1, tab2, tab3 = st.tabs(["Recomendaciones", "Estadisticas", "Datos"])

with tab1:
    st.header(f"Recomendaciones para Cliente {cliente_id}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Productos Comprados")
        productos_cliente = df[df['ClienteID'] == cliente_id][['Producto', 'Cantidad', 'Total']]
        productos_cliente = productos_cliente.groupby('Producto').agg({
            'Cantidad': 'sum',
            'Total': 'sum'
        }).reset_index()
        productos_cliente['Total'] = productos_cliente['Total'].apply(lambda x: f"${x:.2f}")
        st.dataframe(productos_cliente, use_container_width=True, hide_index=True)
        
        total_gastado = df[df['ClienteID'] == cliente_id]['Total'].sum()
        st.metric("Total Gastado", f"${total_gastado:,.2f}")
    
    with col2:
        st.subheader("Productos Recomendados")
        recs = recomendar(cliente_id, matriz, similitud, n=n_recs)
        
        if recs:
            for i, producto in enumerate(recs, 1):
                st.markdown(f"**{i}. {producto}**")
        else:
            st.warning("No hay recomendaciones disponibles")


with tab2:
    st.header("Estadisticas Generales")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Ventas Totales", f"${df['Total'].sum():,.0f}")
    with col2:
        st.metric("Clientes", df['ClienteID'].nunique())
    with col3:
        st.metric("Productos", df['Producto'].nunique())
    with col4:
        st.metric("Transacciones", len(df))
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Top Productos")
        top_productos = df.groupby('Producto')['Total'].sum().sort_values(ascending=False).head(10)
        st.bar_chart(top_productos)
    
    with col2:
        st.subheader("Top Clientes")
        top_clientes = df.groupby('ClienteID')['Total'].sum().sort_values(ascending=False).head(10)
        st.bar_chart(top_clientes)


with tab3:
    st.header("Dataset Completo")
    st.dataframe(df, use_container_width=True)
    
    
    csv = df.to_csv(index=False)
    st.download_button(
        label="Descargar CSV",
        data=csv,
        file_name="datos_ecommerce.csv",
        mime="text/csv"
    )

# Footer
st.sidebar.markdown("---")
st.sidebar.info("Sistema Simplificado de Recomendaciones")
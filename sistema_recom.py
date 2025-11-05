"""
Sistema de Recomendacion E-commerce - VERSION SIMPLIFICADA
Todo en un solo archivo - Facil de ejecutar
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')


def generar_datos_ejemplo():
    
    # Productos
    productos = [
        'Laptop', 'Mouse', 'Teclado', 'Monitor', 'Audifonos',
        'Camara Web', 'USB', 'Disco Duro', 'SSD', 'RAM',
        'Celular', 'Tablet', 'Smartwatch', 'Cargador', 'Cable HDMI'
    ]
    
    np.random.seed(42)
    n_transacciones = 500
    
    data = {
        'ClienteID': np.random.randint(1, 51, n_transacciones),  # 50 clientes falsos
        'Producto': np.random.choice(productos, n_transacciones),
        'Cantidad': np.random.randint(1, 5, n_transacciones),
        'Precio': np.random.uniform(10, 500, n_transacciones).round(2)
    }
    
    df = pd.DataFrame(data)
    df['Total'] = df['Cantidad'] * df['Precio']
    
    print(f"Datos generados: {len(df)} transacciones")
    print(f"Clientes unicos: {df['ClienteID'].nunique()}")
    print(f"Productos unicos: {df['Producto'].nunique()}")
    
    return df

def analizar_datos(df):
    """
    Analisiss
    """
    print("\n" + "="*60)
    print("ANALISIS EXPLORATORIO")
    print("="*60)
    
    print(f"\nPrimeras filas:")
    print(df.head(10))
    
    print(f"\nEstadisticas:")
    print(f"   - Ventas totales: ${df['Total'].sum():,.2f}")
    print(f"   - Ticket promedio: ${df['Total'].mean():,.2f}")
    print(f"   - Producto mas vendido: {df['Producto'].mode()[0]}")
    
    print(f"\nTop 5 Productos por Ventas:")
    top_productos = df.groupby('Producto')['Total'].sum().sort_values(ascending=False).head(5)
    for i, (prod, venta) in enumerate(top_productos.items(), 1):
        print(f"   {i}. {prod}: ${venta:,.2f}")
    
    print(f"\nTop 5 Clientes:")
    top_clientes = df.groupby('ClienteID')['Total'].sum().sort_values(ascending=False).head(5)
    for i, (cliente, gasto) in enumerate(top_clientes.items(), 1):
        print(f"   {i}. Cliente {cliente}: ${gasto:,.2f}")


class SistemaRecomendacion:
    """
    Sistema de recomendacion basado en similitud de clientes
    """
    
    def __init__(self):
        self.matriz_cliente_producto = None
        self.similitud_clientes = None
        
    def entrenar(self, df):
        """
        Entrena el modelo creando matriz de cliente-producto
        """
        print("\n" + "="*60)
        print("ENTRENANDO MODELO")
        print("="*60)
        
        self.matriz_cliente_producto = df.pivot_table(
            index='ClienteID',
            columns='Producto',
            values='Cantidad',
            aggfunc='sum',
            fill_value=0
        )
        
        print(f"\nMatriz creada:")
        print(f"   - Clientes: {self.matriz_cliente_producto.shape[0]}")
        print(f"   - Productos: {self.matriz_cliente_producto.shape[1]}")
        
        print("\nCalculando similitudes...")
        self.similitud_clientes = cosine_similarity(self.matriz_cliente_producto)
        
        print("Modelo entrenado exitosamente")
        
    def recomendar(self, cliente_id, n=5):
        """
        Genera recomendaciones para un cliente
        """
        if cliente_id not in self.matriz_cliente_producto.index:
            return None
        
        # Obtener indice del cliente
        idx = self.matriz_cliente_producto.index.get_loc(cliente_id)
        
        # Obtener clientes similares
        similitudes = self.similitud_clientes[idx]
        clientes_similares = np.argsort(similitudes)[::-1][1:6]  # Top 5 similares
        
        productos_comprados = self.matriz_cliente_producto.loc[cliente_id]
        productos_comprados = productos_comprados[productos_comprados > 0].index.tolist()
        
        recomendaciones = {}
        
        for cliente_similar_idx in clientes_similares:
            cliente_similar_id = self.matriz_cliente_producto.index[cliente_similar_idx]
            productos_similar = self.matriz_cliente_producto.loc[cliente_similar_id]
            
            for producto in productos_similar.index:
                if producto not in productos_comprados and productos_similar[producto] > 0:
                    if producto not in recomendaciones:
                        recomendaciones[producto] = 0
                    recomendaciones[producto] += similitudes[cliente_similar_idx] * productos_similar[producto]
        
        # Ordenar y retornar top N
        top_recomendaciones = sorted(recomendaciones.items(), key=lambda x: x[1], reverse=True)[:n]
        
        return [prod for prod, score in top_recomendaciones]


def evaluar_modelo(modelo, df):
    """
    Evaluacion basica del modelo
    """
    print("\n" + "="*60)
    print("EVALUACION DEL MODELO")
    print("="*60)
    
    clientes = df['ClienteID'].unique()
    clientes_con_recs = 0
    
    for cliente in clientes[:20]:  # Evaluar con 20 clientes
        recs = modelo.recomendar(cliente)
        if recs and len(recs) > 0:
            clientes_con_recs += 1
    
    cobertura = (clientes_con_recs / 20) * 100
    print(f"\nCobertura: {cobertura:.1f}%")
    print(f"   (Clientes que reciben recomendaciones)")



def demostrar_recomendaciones(modelo, df, n_ejemplos=3):
    """
    Muestra ejemplos de recomendaciones
    """
    print("\n" + "="*60)
    print("EJEMPLOS DE RECOMENDACIONES")
    print("="*60)
    
    clientes = df['ClienteID'].unique()[:n_ejemplos]
    
    for cliente in clientes:
        print(f"\n{'='*60}")
        print(f"CLIENTE {cliente}")
        print(f"{'='*60}")
        
        productos_cliente = df[df['ClienteID'] == cliente]['Producto'].unique()
        print(f"\nProductos comprados:")
        for i, prod in enumerate(productos_cliente, 1):
            print(f"   {i}. {prod}")
        
        recomendaciones = modelo.recomendar(cliente, n=5)
        
        if recomendaciones:
            print(f"\nRecomendaciones:")
            for i, prod in enumerate(recomendaciones, 1):
                print(f"   {i}. {prod}")
        else:
            print("\nNo hay recomendaciones disponibles")



def main():
    """
    Ejecuta todo el pipeline
    """
    print("\n" + "="*60)
    print("SISTEMA DE RECOMENDACION E-COMMERCE")
    print("Version Simplificada")
    print("="*60)
    
    df = generar_datos_ejemplo()
    
    analizar_datos(df)
    
    modelo = SistemaRecomendacion()
    modelo.entrenar(df)
    
    evaluar_modelo(modelo, df)
    
    demostrar_recomendaciones(modelo, df, n_ejemplos=3)
    
    print("\n" + "="*60)
    print("PROCESO COMPLETADO")
    print("="*60)
    
    return modelo, df

if __name__ == "__main__":
    modelo, datos = main()
    
    print("\n" + "="*60)
    print("MODO INTERACTIVO")
    print("="*60)
    print("\nPuedes usar el modelo asi:")
    print(">>> recomendaciones = modelo.recomendar(cliente_id=1, n=5)")
    print(">>> print(recomendaciones)")
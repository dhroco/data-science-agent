#!/usr/bin/env python3
"""
Script para verificar el contenido de un wheel file.

Muestra todos los archivos incluidos en el wheel y verifica si
data_agent_dataset_config.json está presente.
"""

import sys
import zipfile
from pathlib import Path

def check_wheel_contents(wheel_path: str):
    """Verifica el contenido de un wheel file."""
    wheel_file = Path(wheel_path)
    
    if not wheel_file.exists():
        print(f"❌ Error: El archivo {wheel_path} no existe")
        return False
    
    print(f"📦 Verificando contenido del wheel: {wheel_file.name}")
    print("=" * 70)
    
    try:
        with zipfile.ZipFile(wheel_file, 'r') as z:
            all_files = z.namelist()
            
            # Buscar el archivo de configuración
            config_files = [f for f in all_files if 'data_agent_dataset_config.json' in f]
            
            print(f"\n✅ Total de archivos en el wheel: {len(all_files)}")
            
            if config_files:
                print(f"\n✅ Archivo de configuración encontrado:")
                for f in config_files:
                    print(f"   - {f}")
                    # Mostrar el contenido del archivo
                    try:
                        content = z.read(f).decode('utf-8')
                        print(f"     Tamaño: {len(content)} bytes")
                        print(f"     Primeras líneas:")
                        for line in content.split('\n')[:5]:
                            print(f"       {line}")
                    except Exception as e:
                        print(f"     ⚠️  Error al leer contenido: {e}")
            else:
                print(f"\n❌ Archivo data_agent_dataset_config.json NO encontrado en el wheel")
                print(f"\n📋 Archivos relacionados con 'config' o 'dataset':")
                related = [f for f in all_files if 'config' in f.lower() or 'dataset' in f.lower()]
                if related:
                    for f in related:
                        print(f"   - {f}")
                else:
                    print("   (ninguno)")
            
            print(f"\n📋 Estructura de directorios principales:")
            dirs = set()
            for f in all_files:
                parts = f.split('/')
                if len(parts) > 1:
                    dirs.add(parts[0])
            for d in sorted(dirs)[:10]:  # Mostrar primeros 10
                print(f"   - {d}/")
            if len(dirs) > 10:
                print(f"   ... y {len(dirs) - 10} directorios más")
            
            return len(config_files) > 0
            
    except zipfile.BadZipFile:
        print(f"❌ Error: {wheel_path} no es un archivo ZIP válido")
        return False
    except Exception as e:
        print(f"❌ Error al leer el wheel: {e}")
        return False


def main():
    """Función principal."""
    # Buscar el wheel file en deployment/
    wheel_paths = [
        "deployment/data_science-0.1.0-py3-none-any.whl",
        "data-science/deployment/data_science-0.1.0-py3-none-any.whl",
    ]
    
    # También buscar cualquier wheel en deployment/
    deployment_dir = Path("deployment")
    if not deployment_dir.exists():
        deployment_dir = Path("data-science/deployment")
    
    if deployment_dir.exists():
        wheels = list(deployment_dir.glob("*.whl"))
        if wheels:
            wheel_paths.insert(0, str(wheels[0]))
    
    # Intentar con el primer wheel encontrado
    wheel_found = False
    for wheel_path in wheel_paths:
        if Path(wheel_path).exists():
            found = check_wheel_contents(wheel_path)
            wheel_found = True
            if found:
                print("\n✅ El archivo de configuración ESTÁ incluido en el wheel")
                sys.exit(0)
            else:
                print("\n❌ El archivo de configuración NO está incluido en el wheel")
                print("\n💡 Solución: Reconstruye el wheel después de actualizar pyproject.toml")
                sys.exit(1)
    
    if not wheel_found:
        print("❌ No se encontró ningún wheel file")
        print(f"   Buscado en: {', '.join(wheel_paths)}")
        print("\n💡 Solución: Construye el wheel primero con:")
        print("   cd data-science")
        print("   uv build --out-dir deployment")
        sys.exit(1)


if __name__ == "__main__":
    main()







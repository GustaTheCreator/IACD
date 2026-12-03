"""
Utilities package - Funções compartilhadas
"""

from .influxdb import create_influxdb_client, get_write_api

__all__ = ['create_influxdb_client', 'get_write_api']

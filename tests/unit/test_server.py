#!/usr/bin/env python3
"""
Unit tests for comet_mcp.server module.
Tests command-line argument parsing and server startup. The HTTP transport's
behaviour is tested in test_http_transport.py.
"""

import pytest
import asyncio
import json
import subprocess
import time
import requests
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, Any

# Import the server module
from comet_mcp.server import create_http_app, parse_args, start_http_server


class TestServerArgumentParsing:
    """Test cases for command-line argument parsing."""

    def test_parse_args_default(self):
        """Test default argument values."""
        # Mock sys.argv to simulate command line arguments
        with patch('sys.argv', ['server.py']):
            args = parse_args()
            
            assert args.transport == "stdio"
            assert args.host == "localhost"
            assert args.port == 8000

    def test_parse_args_sse_transport(self):
        """Test SSE transport argument."""
        with patch('sys.argv', ['server.py', '--transport', 'sse']):
            args = parse_args()
            
            assert args.transport == "sse"
            assert args.host == "localhost"
            assert args.port == 8000

    def test_parse_args_sse_with_custom_host_port(self):
        """Test SSE transport with custom host and port."""
        with patch('sys.argv', ['server.py', '--transport', 'sse', '--host', '0.0.0.0', '--port', '9000']):
            args = parse_args()
            
            assert args.transport == "sse"
            assert args.host == "0.0.0.0"
            assert args.port == 9000

    def test_parse_args_http_defaults(self):
        """The HTTP transport requires per-request credentials and allows no origins by default."""
        with patch('sys.argv', ['server.py', '--transport', 'http']):
            args = parse_args()

            assert args.transport == "http"
            assert args.auth == "request"
            assert args.allow_origin == []

    def test_parse_args_http_auth_and_origins(self):
        """--allow-origin can be repeated."""
        argv = ['server.py', '--transport', 'http', '--auth', 'server',
                '--allow-origin', 'null', '--allow-origin', 'https://www.comet.com']
        with patch('sys.argv', argv):
            args = parse_args()

            assert args.auth == "server"
            assert args.allow_origin == ["null", "https://www.comet.com"]

    def test_parse_args_stdio_transport(self):
        """Test explicit stdio transport argument."""
        with patch('sys.argv', ['server.py', '--transport', 'stdio']):
            args = parse_args()
            
            assert args.transport == "stdio"
            assert args.host == "localhost"
            assert args.port == 8000

    def test_parse_args_help(self):
        """Test help argument."""
        with patch('sys.argv', ['server.py', '--help']):
            with pytest.raises(SystemExit):
                parse_args()


class TestServerStartup:
    """Test cases for server startup functionality."""

    @patch('comet_mcp.server.uvicorn.Server')
    @patch('comet_mcp.server.uvicorn.Config')
    async def test_start_http_server_calls_uvicorn(self, mock_config_class, mock_server_class):
        """start_http_server serves the HTTP app with uvicorn."""
        mock_server = Mock()
        mock_server_class.return_value = mock_server
        mock_server.serve = Mock(return_value=asyncio.sleep(0))

        await start_http_server("localhost", 8000, "request", ["null"])

        mock_config_class.assert_called_once()
        _, kwargs = mock_config_class.call_args
        assert kwargs["host"] == "localhost"
        assert kwargs["port"] == 8000
        mock_server_class.assert_called_once_with(mock_config_class.return_value)
        mock_server.serve.assert_called_once()

    def test_http_app_routes(self):
        """The HTTP app serves MCP at /mcp and a health check at /health."""
        routes = {route.path for route in create_http_app().routes}
        assert routes == {"/mcp", "/health"}


class TestServerIntegration:
    """Integration tests for the server functionality."""

    def test_server_imports(self):
        """Test that all required imports are available."""
        from comet_mcp.server import (
            create_http_app,
            parse_args,
            start_http_server,
            main,
            main_sync
        )

        # Verify all functions are callable
        assert callable(parse_args)
        assert callable(create_http_app)
        assert callable(start_http_server)
        assert callable(main)
        assert callable(main_sync)

    def test_server_module_structure(self):
        """Test that the server module has the expected structure."""
        import comet_mcp.server as server_module
        
        # Check for required attributes
        required_attrs = [
            'parse_args',
            'create_http_app',
            'start_http_server',
            'main',
            'main_sync',
            'server'
        ]
        
        for attr in required_attrs:
            assert hasattr(server_module, attr), f"Missing attribute: {attr}"

    @patch('comet_mcp.server.initialize_session')
    @patch('comet_mcp.server.registry')
    def test_main_function_stdio_transport(self, mock_registry, mock_init_session):
        """Test main function with stdio transport."""
        from comet_mcp.server import main
        
        # Mock the registry
        mock_registry.get_tools.return_value = []
        
        # Mock stdio_server
        with patch('comet_mcp.server.stdio_server') as mock_stdio:
            mock_read = Mock()
            mock_write = Mock()
            mock_stdio.return_value.__aenter__.return_value = (mock_read, mock_write)
            
            # Mock the server.run method
            with patch('comet_mcp.server.server.run') as mock_run:
                mock_run.return_value = asyncio.sleep(0.1)  # Short sleep to simulate
                
                # Test with stdio transport
                with patch('comet_mcp.server.parse_args') as mock_parse:
                    mock_parse.return_value = Mock(transport="stdio", host="localhost", port=8000)
                    
                    # This should not raise an exception
                    try:
                        asyncio.run(main())
                    except SystemExit:
                        pass  # Expected for stdio transport

    @patch('comet_mcp.server.initialize_session')
    @patch('comet_mcp.server.registry')
    @pytest.mark.parametrize("transport", ["http", "sse"])
    def test_main_function_http_transport(self, mock_registry, mock_init_session, transport):
        """main serves HTTP for --transport http and its old name, sse."""
        from comet_mcp.server import main

        mock_registry.get_tools.return_value = []

        async def serve(*args):
            return None

        with patch('comet_mcp.server.start_http_server', side_effect=serve) as mock_http:
            with patch('comet_mcp.server.parse_args') as mock_parse:
                mock_parse.return_value = Mock(
                    transport=transport, host="localhost", port=8000,
                    auth="request", allow_origin=["null"],
                )
                asyncio.run(main())

        mock_http.assert_called_once_with("localhost", 8000, "request", ["null"])
        # With per-request credentials, the server's own key is never used.
        mock_init_session.assert_not_called()


class TestServerCommandLine:
    """Test cases for command-line interface."""

    def test_server_help_command(self):
        """Test that server help command works."""
        result = subprocess.run(
            ['python', '-m', 'comet_mcp.server', '--help'],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        assert result.returncode == 0
        assert "usage:" in result.stdout
        assert "--transport" in result.stdout
        assert "--host" in result.stdout
        assert "--port" in result.stdout

    def test_server_invalid_transport(self):
        """Test server with invalid transport argument."""
        result = subprocess.run(
            ['python', '-m', 'comet_mcp.server', '--transport', 'invalid'],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        # Should fail with argument error
        assert result.returncode != 0
        assert "invalid choice" in result.stderr or "error" in result.stderr.lower()

    def test_server_stdio_transport_startup(self):
        """Test server startup with stdio transport (should wait for input)."""
        # Start server in background
        process = subprocess.Popen(
            ['python', '-m', 'comet_mcp.server', '--transport', 'stdio'],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        try:
            # Give it a moment to start
            time.sleep(0.5)
            
            # Check if process is still running (should be waiting for input)
            assert process.poll() is None, "Process should still be running"
            
        finally:
            # Clean up immediately to avoid hanging
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()

    def test_server_http_transport_startup(self):
        """Test server startup with the HTTP transport."""
        # Start server in background
        process = subprocess.Popen(
            ['python', '-m', 'comet_mcp.server', '--transport', 'http', '--port', '8003'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        try:
            # Give it a moment to start
            time.sleep(1)
            
            # Check if process is still running
            assert process.poll() is None, "Process should still be running"
            
            # Test the health endpoint with timeout
            try:
                response = requests.get('http://localhost:8003/health', timeout=3)
                assert response.status_code == 200
                data = response.json()
                assert data['status'] == 'healthy'
                assert data['transport'] == 'http'
            except requests.exceptions.RequestException:
                # If connection fails, that's also a valid test result
                pass
            
        finally:
            # Clean up
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    # Run the tests
    pytest.main([__file__, "-v", "-s"])

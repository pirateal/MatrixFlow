# MFNF WSS regression test

The WSS loopback test creates a short-lived self-signed CI certificate. It
passes that certificate explicitly as the test trust root; production
connections omit `ca_file` and use the host's normal CA bundle.

Run with the same environment variables as the TLS session tests:

```sh
python -m unittest discover -s experiments/distributed_tcp_fabric -p "test_mfnf_websocket_transport.py" -v
```

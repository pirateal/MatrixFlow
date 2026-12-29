#!/usr/bin/env python3
"""Import gateway helpers without requiring an Ollama daemon."""
import importlib.util, sys
spec=importlib.util.spec_from_file_location("matrixflow_gateway","runner-chat/server.py")
module=importlib.util.module_from_spec(spec); sys.modules[spec.name]=module; spec.loader.exec_module(module)
normalize_openai_messages=module.normalize_openai_messages
split_reasoning=module.split_reasoning
exec(compile(open("runner-chat/tests/test_openai_proxy.py").read(),"runner-chat/tests/test_openai_proxy.py","exec"))

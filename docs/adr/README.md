# Architecture Decision Records

프로젝트의 주요 설계 결정을 기록합니다.

| ADR | 상태 | 내용 |
|---|---|---|---|---|
| [0001-technology-stack.md](0001-technology-stack.md) | Accepted | Python, PyTorch, 자체 구현, HuggingFace Hub, uv, 하드웨어 |
| [0002-gpt2-model-approach.md](0002-gpt2-model-approach.md) | Accepted | GPT-2 첫 모델, tiktoken, 가중치 변환 |
| [0003-high-level-api.md](0003-high-level-api.md) | Accepted | LLM 클래스, generate.py → llm.py 통합, __init__.py 제거 |
| [0004-evaluation-system.md](0004-evaluation-system.md) | Accepted | 평가 시스템 (eval/), golden 기반 correctness, tokens/sec, peak memory |
| [0005-openai-compatible-api.md](0005-openai-compatible-api.md) | Accepted | FastAPI + uvicorn, /v1/chat/completions, SSE streaming, stop 파라미터 |
| [0006-reference-golden.md](0006-reference-golden.md) | Accepted | Golden 생성 방식을 HF transformers 참조 기준으로 변경 |
| [0007-performance-metrics.md](0007-performance-metrics.md) | Accepted | 성능 평가 메트릭 변경: tokens/sec → TTFT, ITL, throughput |
| [0008-evaluation-baseline-comparison.md](0008-evaluation-baseline-comparison.md) | Accepted | 평가 결과 저장(--save), 이전 baseline과 자동 diff 비교 |
| [0009-device-support-and-gpu-memory-evaluation.md](0009-device-support-and-gpu-memory-evaluation.md) | Accepted | 디바이스 자동 감지 및 가속 디바이스별 GPU 메모리 측정/비교 |
| [0010-llama-model-approach.md](0010-llama-model-approach.md) | Accepted | LLaMA 모델 레지스트리, AutoTokenizer, per-model load_weights |
| [0011-kv-cache.md](0011-kv-cache.md) | Accepted | KV cache (GPT-2/LLaMA), prefill/decode 2단계, 호출별 동적 캐시 할당 |

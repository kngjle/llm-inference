# Architecture Decision Records

프로젝트의 주요 설계 결정을 기록합니다.

| ADR | 상태 | 내용 |
|---|---|---|
| [0001-technology-stack.md](0001-technology-stack.md) | Accepted | Python, PyTorch, 자체 구현, HuggingFace Hub, uv, 하드웨어 |
| [0002-gpt2-model-approach.md](0002-gpt2-model-approach.md) | Accepted | GPT-2 첫 모델, tiktoken, 가중치 변환 |
| [0003-high-level-api.md](0003-high-level-api.md) | Accepted | LLM 클래스, generate.py → llm.py 통합, __init__.py 제거 |

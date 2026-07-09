# ADR-0003: High-Level API (LLM Class)

**Status:** Accepted

## Context

초기 API는 사용자가 직접 모델 로딩, 토크나이저 생성, generate() 호출을 각각 수행해야 했습니다:

```python
from llm_inference.model import GPT2Model, GPTConfig
from llm_inference.weight_loader import load_gpt2_weights
from llm_inference.tokenizer import GPT2Tokenizer
from llm_inference.generate import generate
from llm_inference.hub.config import load_config_dict, resolve_repo_id

repo_id = resolve_repo_id("gpt2")
config_dict = load_config_dict(repo_id)
config = GPTConfig.from_hf_config(config_dict)
model = GPT2Model(config)
model = load_gpt2_weights(model, repo_id=repo_id)
tokenizer = GPT2Tokenizer()
output = generate(model, tokenizer, "Hello", max_tokens=50)
```

이는 총 5개의 import와 7개의 실행문이 필요해 사용자 경험이 좋지 않았습니다.

## Decision

### LLM 클래스 도입

`LLM` 클래스 하나로 모든 로직을 캡슐화합니다:

- `__init__(model_name, device)`: 내부에서 repo_id resolve, config 로드, 모델 생성, 가중치 로드, 토크나이저 생성을 한 번에 처리
- `generate(prompt, max_tokens, temperature, top_k, top_p)`: 자동회귀 생성 루프 실행
- `__call__(prompt, **kwargs)`: `generate()`의 편의 alias

### generate.py 제거

기존 `generate.py`의 자동회귀 루프 로직을 `LLM.generate()` 메서드로 inline했습니다. 별도 파일로 분리할 만큼 복잡하지 않고, 오히려 `LLM` 클래스의 일관성을 해친다고 판단했습니다.

### __init__.py 제거

`__init__.py`가 단순 re-export만 수행하여 불필요한 레이어였습니다. 사용자는 직접 `from llm_inference.llm import LLM`으로 import합니다.

## Consequences

### 장점
- 사용자 코드가 `from llm_inference.llm import LLM` 단 1줄의 import, 2줄의 실행문으로 단축
- `LLM` 객체가 모델 수명 주기(로딩, 생성, 디바이스 관리)를 일관되게 관리
- generate 로직이 LLM 클래스에 포함되어 응집도 향상
- CLI 코드도 `LLM` 클래스로 단순화되어 유지보수 용이

### 단점
- 저수준 API(model, tokenizer, sampler)를 직접 사용하려면 여전히 개별 import 필요
  (단, 이는 고수준 API 도입 목적과 반대되는 사용 케이스이므로 문제되지 않음)

## Alternatives

| 대안 | 기각 이유 |
|---|---|
| generate.py 유지 + LLM 클래스가 위임 | 호출 레이어만 하나 더 생겨 불필요한 추상화 |
| 함수형 API (`generate(model, tokenizer, ...)`) | 상태 관리(model, tokenizer)가 불편, 매번 인자 전달 필요 |

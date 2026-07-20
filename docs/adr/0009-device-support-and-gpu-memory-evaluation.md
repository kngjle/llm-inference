# ADR-0009: Device Support and GPU Memory Evaluation

**Status:** Accepted

## Context

- **디바이스 자동 감지 미비**: 기존 엔진은 기본적으로 CPU 모드로 동작하며, MPS(Metal Performance Shaders) 등 하드웨어 가속 디바이스를 수동으로 지정해야 했습니다. macOS(Apple Silicon) 등 최신 하드웨어 환경을 십분 활용하기 위해서는 수동 지정 없이 가속 디바이스를 자동으로 감지하고 적용할 필요가 있었습니다.
- **GPU 메모리 측정 한계**: 기존 자원 효율성 평가는 `resource.getrusage`를 이용한 OS 수준의 RSS(Resident Set Size)만 측정했습니다. 하지만 PyTorch MPS 또는 CUDA 디바이스 상에서 할당/예약된 GPU 메모리는 이 CPU-side RSS 측정 범위에 포착되지 않아, MPS/CUDA 가동 시 메모리 사용량이 극단적으로 적게 측정되는 왜곡 현상이 있었습니다.

## Decision

### 1. 디바이스 자동 감지 및 인자 전달 일반화
- `LLM` 클래스 및 OpenAI 호환 API 서버(`server.py`), CLI(`cli.py`)에서 `device` 기본값을 `None`으로 수정했습니다.
- `device`가 주어지지 않은(`None`) 경우, `torch.backends.mps.is_available()`를 체크하여 MPS가 지원되면 `"mps"`를, 그렇지 않으면 `"cpu"`를 기본 디바이스로 자동 선택합니다.

### 2. E2E 자원 효율성 메트릭 분리 및 GPU 메모리 측정 도입
- 단일 `peak_memory_mb` 메트릭을 **`peak_rss_mb`**와 **`peak_gpu_mem_mb`** 두 가지로 세분화했습니다.
  - **`peak_rss_mb`**: CPU-side 물리 메모리 사용량 (기존 RSS 측정과 동일)
  - **`peak_gpu_mem_mb`**: MPS 또는 CUDA 가동 시 실제 디바이스 상에서 예약된 GPU 메모리 (Reserved Memory) Peak 측정
- GPU 메모리 측정 방법:
  - **MPS**: `torch.mps.driver_allocated_memory()`를 호출하여 Metal 드라이버에서 예약/할당된 메모리를 MB 단위로 산출합니다.
  - **CUDA**: `torch.cuda.memory_reserved()`를 활용해 GPU 캐시 풀에 확보된 메모리를 산출합니다.
  - **CPU**: GPU 메모리 지표가 생성되지 않으며 (`None` 또는 `null`), 최종 리포트에서도 생략됩니다.
- 측정 타이밍: 복잡한 텐서 프로파일링을 지양하고 추론 엔진 내부 코드를 오염시키지 않기 위해, E2E 생성이 모두 완료된 직후(allocator가 메모리를 잡고 있는 시점) 1회만 측정하여 peak 값으로 간주합니다.

### 3. 평가 도구에 `--device` CLI 옵션 추가
- `eval/run.py` 실행 시 특정 디바이스를 명시적으로 전달할 수 있도록 `--device` 옵션을 추가했습니다.
- `llm = LLM(args.model, device=args.device)` 형태로 주입하여 가동 디바이스를 수동 오버라이드할 수 있습니다.

### 출력 및 비교(Diff) 예시
- **MPS 가동 시 콘솔 출력**:
  ```
  efficiency   rss=1442.8 MB  gpu=4216.5 MB
  ```
- **CPU 가동 시 콘솔 출력**:
  ```
  efficiency   rss=2953.0 MB peak
  ```
- **이전 실행 결과와의 비교(Diff)**:
  ```
  efficiency   peak rss    2953.0 → 1442.8 MB  (-1510.2 MB / -51.1%)
               peak gpu    null → 4216.5 MB  (+4216.5 MB / )
  ```

## Consequences

### 장점
- **하드웨어 가속 기본 적용**: Apple Silicon 등 가속 환경에서 추가 설정 없이 최적화된 성능(MPS)으로 실행됩니다.
- **공정한 자원 비교**: CPU 모드와 GPU(MPS/CUDA) 모드 간의 메모리 사용량을 누락 없이 정량적으로 비교할 수 있습니다.
- **디바이스 수동 평가 기능**: `--device` 파라미터로 동일 머신 내 CPU vs MPS 등 직접 비교 벤치마크 및 비교 결과 저장이 용이해졌습니다.

### 단점
- **하위 호환성 단절**: 결과 구조가 `peak_memory_mb` 단일 값에서 dict 형태로 변경되었기 때문에, 기존 저장된 baseline 파일(`eval/results/*.json`)과 비교 시 호환되지 않을 수 있습니다. `--save` 옵션으로 새로운 baseline을 다시 저장해야 합니다.
- **정밀한 실시간 Peak 측정의 부재**: 추론 중간의 일시적인 activation peak을 완벽히 수동 트래킹하지 않고 완료 시점의 driver reserved memory를 측정하므로 미세한 편차가 있을 수 있습니다. 다만, 가중치가 대부분인 LLM 특성상 벤치마크용으로는 충분히 안정적인 지표입니다.

## Alternatives

| 대안 | 기각 이유 |
|---|---|
| E2E 중간에 백그라운드 스레드로 GPU 메모리 샘플링 | 추론 E2E latency에 노이즈를 주며, GIL 등의 영향으로 구현 복잡도 상승 |
| CUDA `max_memory_reserved()`와 유사한 MPS 전용 Peak 기능 탐색 | PyTorch MPS 백엔드에서는 아직 공식적인 peak memory stats API를 제공하지 않음 |

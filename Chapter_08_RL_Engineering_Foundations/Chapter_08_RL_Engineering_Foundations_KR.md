**Volume 10. Reinforcement Learning**

# 08. RL Engineering Foundations

## 08.00 RL System Architecture

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

강화학습 시스템 아키텍처(Reinforcement Learning System Architecture)는 학습(Learning), 의사결정(Decision-Making), 환경 상호작용(Environmental Interaction), 성능 평가(Performance Evaluation)를 담당하는 소프트웨어 구성 요소의 구조적 조직을 정의한다. 수학적 정식화(Mathematical Formulation)가 에이전트(Agent)의 행동 최적화 방법을 설명한다면, 시스템 아키텍처는 이러한 정식화를 신뢰성 있고 실행 가능하며 유지보수 및 재현이 가능한 공학적 솔루션(Engineering Solution)으로 변환하는 방법을 결정한다.

일반적으로 사전에 정의된 데이터셋(Dataset)을 기반으로 동작하는 지도학습(Supervised Learning) 시스템과 달리, 강화학습(Reinforcement Learning) 시스템은 환경과의 상호작용을 통해 지속적으로 경험(Experience)을 생성한다. 에이전트는 자신의 행동을 통해 학습 데이터의 분포(Data Distribution)에 영향을 미친다. 따라서 아키텍처는 동적인 폐루프 프로세스(Closed-Loop Process) 내에서 경험 생성, 정책 실행(Policy Execution), 학습 갱신(Learning Update), 환경 피드백(Environmental Feedback)을 조정해야 한다.

강화학습 시스템의 기본 아키텍처는 환경(Environment), 에이전트(Agent), 상호작용 인터페이스(Interaction Interface), 학습 메커니즘(Learning Mechanism), 경험 관리 구성 요소(Experience Management Component), 평가 서브시스템(Evaluation Subsystem)으로 구성된다. 각 구성 요소는 표준화된 인터페이스(Standardized Interface)를 통해 정보를 교환하면서 독립적인 역할을 수행한다. 이러한 분리 구조는 전체 학습 시스템을 불필요하게 재구성하지 않고도 개별 구성 요소를 수정할 수 있도록 한다.

환경(Environment)은 에이전트가 상호작용하는 외부 시스템(External System)을 의미한다. 환경은 관측 공간(Observation Space), 행동 공간(Action Space), 전이 동역학(Transition Dynamics), 보상 메커니즘(Reward Mechanism), 에피소드 종료 조건(Episode Termination Condition)을 정의한다. 응용 분야에 따라 환경은 수학적 시뮬레이션(Mathematical Simulation), 게임(Game), 로봇 플랫폼(Robotic Platform), 산업 프로세스(Industrial Process)를 나타낼 수 있다. 환경의 구현 방식은 학습이 수행되는 운영 조건을 결정한다.

에이전트(Agent)는 아키텍처에서 의사결정을 담당하는 구성 요소이다. 에이전트는 관측값(Observation)을 수신하고, 정책(Policy)에 따라 행동을 선택하며, 축적된 경험을 활용하여 내부 표현(Internal Representation)을 갱신한다. 고전적 강화학습(Classical Reinforcement Learning)에서는 이러한 표현이 가치 테이블(Value Table) 또는 선형 함수 근사기(Linear Function Approximator)로 구성될 수 있다. 더욱 발전된 아키텍처는 신경망(Neural Network)과 학습된 환경 모델(Learned Environmental Model)을 통해 동일한 원리를 확장한다.

상호작용 인터페이스(Interaction Interface)는 에이전트와 환경 사이의 표준화된 통신 메커니즘(Communication Mechanism)을 구축한다. Gymnasium은 일관된 환경 초기화(Environment Initialization), 재설정 연산(Reset Operation), 행동 실행(Action Execution), 관측값 획득(Observation Retrieval)을 통해 실용적인 기반을 제공한다. 표준화된 인터페이스는 환경별 수정 작업을 최소화하면서 다양한 강화학습 알고리즘이 여러 벤치마크 환경(Benchmark Environment)에서 동작할 수 있도록 한다.

관측 처리 구성 요소(Observation Processing Component)는 환경 정보를 학습과 의사결정에 적합한 표현으로 변환한다. 단순한 환경은 이산 상태 식별자(Discrete State Identifier)를 제공할 수 있지만, 연속 환경(Continuous Environment)은 수치적 특징 벡터(Numerical Feature Vector)를 필요로 한다. 더욱 복잡한 시스템은 정규화(Normalization), 상태 이산화(State Discretization), 타일 코딩(Tile Coding), 이미지 전처리(Image Preprocessing)를 포함할 수 있다. 관측값 변환 과정에서는 학습 목표와 관련된 정보가 보존되어야 한다.

행동 선택 구성 요소(Action Selection Component)는 관측값 또는 상태 표현(State Representation)을 실행 가능한 행동으로 변환하는 행동 정책(Behavior Policy)을 구현한다. 입실론 탐욕 선택(Epsilon-Greedy Selection), 소프트맥스 샘플링(Softmax Sampling), 신뢰도 기반 전략(Confidence-Based Strategy)과 같은 탐색 메커니즘(Exploration Mechanism)을 이 구성 요소에 통합할 수 있다. 행동 선택과 학습 갱신을 분리하면 유연성(Flexibility)이 향상되고 다양한 탐색 전략을 체계적으로 비교할 수 있다.

학습 메커니즘(Learning Mechanism)은 환경 피드백을 활용하여 에이전트의 내부 지식(Internal Knowledge)을 갱신한다. 동적 계획법(Dynamic Programming)은 이용 가능한 전이 모델(Transition Model)을 활용하고, 몬테카를로 방법(Monte Carlo Method)은 샘플링된 반환값(Sampled Return)을 처리하며, 시간차 학습(Temporal Difference Learning)은 부트스트래핑(Bootstrapping)을 통해 추정값을 갱신한다. 이러한 알고리즘은 서로 다른 수학적 절차를 사용하지만, 초기화, 행동 선택, 매개변수 갱신(Parameter Update)을 위한 공통 아키텍처 인터페이스를 공유할 수 있다.

경험 관리(Experience Management)는 상호작용 데이터(Interaction Data)를 수집하고 조직화하며 저장하고 검색하는 메커니즘을 제공한다. 일반적으로 전이(Transition)는 현재 관측값, 선택된 행동, 수신된 보상(Reward), 다음 관측값, 에피소드 경계 정보(Episode Boundary Information)를 포함한다. 알고리즘에 따라 경험은 즉시 처리되거나, 완전한 에피소드(Episode) 단위로 축적되거나, 이후 학습에 활용하기 위해 재사용 가능한 경험 버퍼(Experience Buffer)에 저장될 수 있다.

학습 루프(Training Loop)는 모든 주요 아키텍처 구성 요소의 실행을 조정한다. 학습 루프는 환경을 초기화하고, 관측값을 획득하며, 행동을 선택하고, 환경 전이를 실행하며, 보상을 수집하고, 학습 갱신을 호출한다. 종료(Termination)와 절단(Truncation)을 올바르게 처리하는 것은 매우 중요하다. 환경의 종료 상태(Terminal State)와 외부에서 부과된 시간 제한(Time Limit)은 가치 추정(Value Estimation) 및 부트스트래핑(Bootstrapping)에 서로 다른 영향을 미치기 때문이다.

프레임워크 선택(Framework Selection)은 학습 아키텍처의 계산 기반(Computational Foundation)을 구축한다. 본 시리즈에서는 텐서 연산(Tensor Computation) 또는 신경망이 필요한 학습 구성 요소를 구현하기 위한 기본 프레임워크로 PyTorch를 사용한다. 고전적 테이블 기반 방법(Classical Tabular Method)은 불필요한 딥러닝 의존성(Deep Learning Dependency)으로부터 독립적으로 유지하며, TensorFlow와 JAX는 프레임워크별 고유 개념(Framework-Specific Concept)에 대한 별도의 설명이 필요한 경우에 도입한다.

공통 에이전트 코어(Common Agent Core)는 재사용 가능한 책임과 표준화된 인터페이스를 정의함으로써 강화학습 구현 전반의 일관성(Consistency)을 향상시킨다. 그러나 아키텍처 재사용(Architectural Reuse)이 교육적 투명성(Educational Transparency)을 저해해서는 안 된다. 따라서 본 권의 구현 규약(Implementation Convention)은 각각의 알고리즘과 환경 조합에 대해 하나의 독립 실행형 소스 파일(Self-Contained Source File)을 생성하며, 코드 실행 순서(Code Execution Order)를 해당 의사코드(Pseudocode)의 순서와 일치시킨다.

평가 서브시스템(Evaluation Subsystem)은 학습 프로세스와 독립적으로 학습 효과성(Learning Effectiveness)을 측정한다. 주요 측정 지표에는 누적 보상(Cumulative Reward), 에피소드 길이(Episode Length), 성공률(Success Rate), 샘플 효율성(Sample Efficiency), 계산 비용(Computational Cost), 성능 변동성(Performance Variability)이 포함된다. 이동평균(Moving Average)은 학습 진행 상황을 파악하는 데 유용한 지표를 제공하며, 독립적인 평가 에피소드(Evaluation Episode)는 실제 정책 개선(Policy Improvement)과 탐색 행동으로 발생한 일시적인 성능 향상을 구분하는 데 도움을 준다.

재현성(Reproducibility)과 운영 신뢰성(Operational Reliability)을 확보하려면 중앙집중식 구성 관리(Centralized Configuration Management), 제어된 난수 시드(Random Seed), 환경 버전 추적(Environment Version Tracking), 구조화된 로깅(Structured Logging), 체계적인 체크포인트 관리(Checkpoint Management)가 필요하다. 실험 대기열(Experiment Queue)과 표준화된 결과 테이블(Standardized Result Table)은 다양한 알고리즘과 환경 간의 의미 있는 비교를 지원한다. 이러한 메커니즘은 본 장에서 개발하는 공학적 실무(Engineering Practice)의 아키텍처 기반을 구축하며, 이후 Volume 30의 심층 강화학습(Deep Reinforcement Learning)으로 확장된다.

## 08.01 Choosing a Framework PyTorch TensorFlow JAX

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

계산 프레임워크(Computational Framework)의 선택은 알고리즘 구현(Algorithm Implementation), 수치 연산(Numerical Computation), 디버깅(Debugging), 하드웨어 활용(Hardware Utilization), 장기적인 소프트웨어 유지보수성(Software Maintainability)에 영향을 미치므로 강화학습(Reinforcement Learning, RL)에서 중요한 공학적 의사결정이다. 강화학습 알고리즘은 수학적으로 특정 프레임워크에 독립적이지만, 실제 구현에서는 일관된 계산 도구와 표준화된 개발 규약(Development Convention)을 활용함으로써 이점을 얻을 수 있다.

본 시리즈에서 고려하는 세 가지 주요 프레임워크는 PyTorch, TensorFlow, JAX이다. 각 프레임워크는 텐서 연산(Tensor Computation), 자동 미분(Automatic Differentiation), 하드웨어 가속(Hardware Acceleration), 수치 최적화(Numerical Optimization) 기능을 제공한다. 그러나 프로그래밍 모델(Programming Model), 실행 메커니즘(Execution Mechanism), 생태계 특성(Ecosystem Characteristic), 공학적 워크플로(Engineering Workflow)에서는 차이가 존재한다. 따라서 프레임워크 선택은 강화학습 시스템의 교육적 목표, 계산 요구사항, 아키텍처 제약조건(Architectural Constraint)을 반영해야 한다.

본 시리즈 전체에서 PyTorch는 텐서 연산(Tensor Operation), 자동 미분(Automatic Differentiation), 신경망 구성 요소(Neural Network Component)가 필요한 강화학습 알고리즘의 기본 구현 프레임워크(Primary Implementation Framework)로 지정된다. TensorFlow와 JAX는 프레임워크별 고유 개념(Framework-Specific Concept)이 의미 있는 교육적 또는 기술적 가치를 제공하는 경우에만 도입한다. 이러한 정책은 고전적 강화학습(Classical Reinforcement Learning)과 심층 강화학습(Deep Reinforcement Learning)을 다루는 각 권에 걸쳐 일관된 구현 기반을 구축한다.

PyTorch는 일반적인 Python 실행 방식을 충실하게 따르는 명령형 프로그래밍 모델(Imperative Programming Model)을 제공한다. 연산은 일반적으로 즉시 실행되므로 개발자는 실행 중에 중간 텐서(Intermediate Tensor)를 검사하고, 수치적 동작(Numerical Behavior)을 분석하며, 구현 오류(Implementation Error)를 식별할 수 있다. 이러한 특성은 환경 상호작용(Environmental Interaction), 조건부 행동 선택(Conditional Action Selection), 학습 갱신(Learning Update)이 동적 제어 흐름(Dynamic Control Flow)을 빈번하게 수반하는 강화학습에서 특히 유용하다.

Autograd라고 불리는 PyTorch의 자동 미분 메커니즘(Automatic Differentiation Mechanism)은 미분 가능한 학습 목적함수(Differentiable Learning Objective)에 대한 효율적인 기울기 계산(Gradient Computation)을 지원한다. 신경망 기반 가치 함수(Neural Value Function), 정책 신경망(Policy Network), 학습된 환경 모델(Learned Environmental Model)은 재사용 가능한 신경망 모듈(Neural Network Module)과 최적화 인터페이스(Optimization Interface)를 활용하여 구현할 수 있다. 이러한 기능은 고전적 함수 근사(Function Approximation) 방법에서 심층 강화학습의 더욱 발전된 신경망 아키텍처로 자연스럽게 전환할 수 있는 기반을 구축한다.

PyTorch는 호환되는 CPU, GPU 및 기타 계산 백엔드(Computational Backend)를 통한 하드웨어 가속(Hardware Acceleration)도 지원한다. 개발자는 기본 알고리즘 구조(Algorithmic Structure)를 유지하면서 계산 장치(Computational Device) 간에 텐서와 신경망 매개변수(Neural Network Parameter)를 이동할 수 있다. 그러나 소규모 테이블 기반 알고리즘(Tabular Algorithm)과 경량 환경(Lightweight Environment)은 일반적인 CPU에서 더욱 효율적으로 실행될 수 있으므로, GPU 가속은 실제 계산 요구사항(Computational Requirement)에 따라 도입해야 한다.

TensorFlow는 즉시 실행(Eager Execution), 그래프 기반 최적화(Graph-Based Optimization), 자동 미분(Automatic Differentiation), 운영 환경 중심의 배포 워크플로(Production-Oriented Deployment Workflow)를 지원하는 포괄적인 계산 프레임워크이다. Keras 프로그래밍 인터페이스(Programming Interface)와의 통합은 신경망 아키텍처의 구축과 관리를 용이하게 한다. TensorFlow는 강화학습 개념이 계산 그래프 실행(Computational Graph Execution), 프레임워크별 최적화(Framework-Specific Optimization), 관련 생태계를 통한 배포(Deployment)를 포함하는 경우에 특히 유용하다.

본 시리즈에서 TensorFlow는 모든 PyTorch 구현을 중복하여 구현하는 용도로 사용되지 않는다. 대신 tf.function을 통한 그래프 컴파일(Graph Compilation), GradientTape를 통한 기울기 계산(Gradient Computation), 프레임워크별 모델 직렬화(Model Serialization)와 같이 TensorFlow가 차별화된 공학적 관점을 제공하는 개념을 선별된 예제를 통해 설명한다. 이러한 선택적 접근 방식(Selective Approach)은 불필요한 구현 중복(Implementation Duplication)을 줄이면서 대안적인 계산 아키텍처(Computational Architecture)를 이해할 수 있는 기회를 유지한다.

JAX는 합성 가능한 함수 변환(Composable Function Transformation)과 함수형 프로그래밍 원리(Functional Programming Principle)를 중심으로 구성된 수치 계산 프레임워크(Numerical Computation Framework)를 제공한다. 주요 기능에는 grad를 통한 자동 미분(Automatic Differentiation), jit를 통한 적시 컴파일(Just-In-Time Compilation), vmap을 통한 자동 벡터화(Automatic Vectorization)가 포함된다. 이러한 변환 기능은 비교적 간결한 수학적 표현(Mathematical Representation)을 유지하면서 수치 함수를 가속 연산(Accelerated Computation)과 병렬 실행(Parallel Execution)에 적합하도록 변환할 수 있게 한다.

JAX의 함수형 프로그래밍 모델(Functional Programming Model)은 모델 매개변수(Model Parameter), 계산 상태(Computational State), 의사난수 생성(Pseudorandom Number Generation)을 명시적으로 관리하도록 유도한다. 이러한 특성은 재현 가능한 확률적 계산(Reproducible Stochastic Computation), 벡터화된 환경 상호작용(Vectorized Environmental Interaction), 대규모 강화학습 실험(Large-Scale Reinforcement Learning Experiment)을 연구하는 데 특히 유용하다. 그러나 효과적인 컴파일을 위해서는 Python 제어 흐름(Control Flow)을 재구성하고 정적 및 동적 계산 인수(Static and Dynamic Computational Argument)를 신중하게 관리해야 할 수 있다.

JAX는 강화학습 주제가 고유한 계산 변환 기능(Computational Transformation)으로부터 이점을 얻을 수 있는 경우에 선택적으로 도입된다. 대표적인 예로는 배치 기반 정책 평가(Batched Policy Evaluation), 병렬 궤적 처리(Parallel Trajectory Processing), 미분 가능한 환경 모델(Differentiable Environmental Model), 함수형 난수 관리(Functional Random Number Management)가 있다. JAX를 포함하는 목적은 프레임워크별 공학적 원리(Framework-Specific Engineering Principle)를 설명하는 것이며, 본 시리즈에서 다루는 모든 알고리즘에 대해 별도의 구현 경로(Implementation Track)를 구축하는 것이 아니다.

고전적 강화학습 알고리즘(Classical Reinforcement Learning Algorithm)은 반드시 딥러닝 프레임워크(Deep Learning Framework)를 필요로 하는 것은 아니다. 다중 슬롯머신 문제(Multi-Armed Bandit), 동적 계획법(Dynamic Programming), 몬테카를로 방법(Monte Carlo Method), 테이블 기반 시간차 학습(Tabular Temporal Difference Learning)은 일반적으로 표준 Python과 NumPy를 활용하여 구현할 수 있다. 이러한 알고리즘에 불필요한 신경망 의존성(Neural Network Dependency)을 도입하면 그에 상응하는 교육적 또는 계산적 이점 없이 구현 복잡성(Implementation Complexity)만 증가하게 된다.

프레임워크 독립적 아키텍처 인터페이스(Framework-Independent Architectural Interface)는 서로 다른 구현 접근 방식 간의 일관성을 유지하는 데 필수적이다. 환경 상호작용(Environment Interaction), 관측 처리(Observation Processing), 행동 선택(Action Selection), 경험 관리(Experience Management), 성능 평가(Performance Evaluation)는 프레임워크별 수치 연산으로부터 논리적으로 분리되어야 한다. Gymnasium은 선택된 계산 프레임워크와 관계없이 강화학습 알고리즘이 표준화된 벤치마크 환경(Standardized Benchmark Environment)과 상호작용할 수 있도록 공통 환경 인터페이스(Common Environment Interface)를 제공한다.

공정한 프레임워크 비교(Fair Framework Comparison)를 위해서는 동등한 알고리즘 정식화(Algorithmic Formulation), 환경 구성(Environment Configuration), 수치 정밀도(Numerical Precision), 하드웨어 자원(Hardware Resource), 평가 프로토콜(Evaluation Protocol)이 필요하다. 실행 속도(Execution Speed)는 컴파일 오버헤드(Compilation Overhead), 메모리 소비량(Memory Consumption), 샘플 효율성(Sample Efficiency), 구현 복잡성과 함께 해석되어야 한다. 계산 성능(Computational Performance)은 워크로드 특성(Workload Characteristic), 실행 전략(Execution Strategy), 활용 가능한 하드웨어 가속 수준에 따라 달라지므로 모든 상황에서 절대적으로 우수한 프레임워크는 존재하지 않는다.

본 장에서 확립한 프레임워크 정책(Framework Policy)은 WG-RL-13 저장소(Repository)를 통해 관리되는 전체 공학적 아키텍처(Engineering Architecture)를 지원한다. 각각의 알고리즘과 환경 조합은 독립 실행형 구현 규약(Standalone Implementation Convention)을 따르며, 실행 가능한 코드(Executable Code)는 해당 의사코드(Pseudocode)와 일치하도록 구성된다. PyTorch는 필요한 경우 기본 계산 기반(Primary Computational Foundation)으로 유지되며, TensorFlow와 JAX는 상호 보완적인 교육용 프레임워크(Complementary Educational Framework)로 활용되어 Volume 10과 Volume 30 사이의 기술적 연속성(Technical Continuity)을 보장한다.

## 08.02 A Common Agent Core Base Classes for Reuse [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

공통 에이전트 코어(Common Agent Core)는 재사용 가능한 소프트웨어 구성 요소(Reusable Software Component)를 통해 강화학습 알고리즘을 구현하기 위한 표준화된 아키텍처 기반(Standardized Architectural Foundation)을 제공한다. 개별 알고리즘은 수학적 정식화(Mathematical Formulation), 탐색 전략(Exploration Strategy), 학습 메커니즘(Learning Mechanism)에서 차이가 있지만, 기본적인 책임과 기능을 공유하는 경우가 많다. 이러한 공통 책임을 식별하면 구현 중복(Implementation Duplication)을 줄이고 일관성(Consistency), 유지보수성(Maintainability), 교육적 명확성(Educational Clarity)을 향상시킬 수 있다.

공통 에이전트 코어는 에이전트 초기화(Agent Initialization), 관측 처리(Observation Processing), 행동 선택(Action Selection), 경험 처리(Experience Handling), 학습 갱신(Learning Update), 정책 평가(Policy Evaluation)를 위한 인터페이스를 구축한다. 이러한 인터페이스는 알고리즘별 구성 요소(Algorithm-Specific Component)가 주변 강화학습 시스템과 통신하는 방법을 정의한다. 공통 운영 책임(Shared Operational Responsibility)을 수학적 학습 절차(Mathematical Learning Procedure)로부터 분리함으로써 개발자는 전체 소프트웨어 아키텍처를 반복적으로 재구성하지 않고도 새로운 알고리즘을 도입할 수 있다.

기본 클래스(Base Class)는 재사용 가능한 강화학습 구성 요소를 조직화하기 위한 실용적인 메커니즘을 제공한다. 일반적인 에이전트 기본 클래스(Agent Base Class)는 공통 속성(Common Attribute), 구성 매개변수(Configuration Parameter), 운영 메서드(Operational Method)를 정의할 수 있으며, 특수화된 하위 클래스(Specialized Subclass)는 알고리즘별 동작을 구현한다. 이러한 상속 기반 구조(Inheritance-Based Organization)는 일관된 인터페이스를 유지하면서 슬롯머신 알고리즘(Bandit Algorithm), 테이블 기반 학습(Tabular Learning), 함수 근사(Function Approximation), 모델 기반 강화학습(Model-Based Reinforcement Learning)의 서로 다른 요구사항을 수용할 수 있도록 한다.

에이전트 초기화(Agent Initialization)는 선택된 학습 알고리즘에 필요한 내부 계산 상태(Internal Computational State)를 설정해야 한다. 공통 구성 매개변수에는 관측 차원(Observation Dimension), 행동 공간 특성(Action Space Characteristic), 학습률(Learning Rate), 할인율(Discount Factor), 탐색 설정(Exploration Setting), 난수 시드(Random Seed)가 포함될 수 있다. 그러나 기본 클래스는 해당 매개변수를 필요로 하지 않는 알고리즘에 불필요한 매개변수를 강제하지 않아야 하며, 아키텍처 표준화(Architectural Standardization)가 인위적인 의존성(Artificial Dependency)을 발생시키지 않도록 해야 한다.

행동 선택 인터페이스(Action Selection Interface)는 에이전트가 환경 관측값(Environmental Observation)을 실행 가능한 행동(Executable Action)으로 변환하는 방법을 정의한다. 다양한 알고리즘은 동일한 개념적 인터페이스(Conceptual Interface)를 통해 탐욕 선택(Greedy Selection), 입실론 탐욕 탐색(Epsilon-Greedy Exploration), 소프트맥스 샘플링(Softmax Sampling), 연속 행동 생성(Continuous Action Generation)을 구현할 수 있다. 행동 선택을 학습 갱신으로부터 분리하면 탐색 메커니즘을 독립적으로 수정할 수 있으며, 서로 다른 행동 구성(Behavioral Configuration)에서도 일관된 평가를 수행할 수 있다.

학습 갱신 인터페이스(Learning Update Interface)는 에이전트의 내부 표현(Internal Representation)을 개선하는 수학적 연산(Mathematical Operation)을 캡슐화(Encapsulation)한다. 몬테카를로 방법(Monte Carlo Method)은 완전한 에피소드(Episode)가 종료된 이후 추정값을 갱신할 수 있지만, 시간차 학습(Temporal Difference Learning)은 일반적으로 개별 전이(Transition) 또는 짧은 시퀀스(Sequence)를 활용하여 갱신을 수행한다. 모델 기반 알고리즘(Model-Based Algorithm)은 추가적으로 계획 절차(Planning Procedure)를 호출할 수 있다. 공통 에이전트 코어는 단일 학습 일정(Learning Schedule)을 강제하지 않으면서 이러한 차이를 수용해야 한다.

경험 처리(Experience Handling)는 일관된 전이 의미 체계(Transition Semantics)를 유지하면서 다양한 학습 패턴(Learning Pattern)을 지원해야 한다. 개별 전이는 일반적으로 관측값(Observation), 행동(Action), 보상(Reward), 다음 관측값(Subsequent Observation), 종료 정보(Termination Information)를 포함한다. 알고리즘의 요구사항에 따라 이러한 전이는 즉시 처리되거나, 궤적(Trajectory)으로 축적되거나, 경험 버퍼(Experience Buffer)에 저장될 수 있다. 재사용 가능한 경험 인터페이스(Experience Interface)는 모든 알고리즘에 동일한 저장 메커니즘(Storage Mechanism)을 요구하지 않으면서 시스템 통합을 단순화한다.

합성(Composition)은 재사용 가능한 강화학습 아키텍처를 구축할 때 상속(Inheritance)을 보완하는 중요한 설계 방식이다. 탐색 전략(Exploration Strategy), 경험 버퍼(Experience Buffer), 관측 변환(Observation Transformation), 로깅 유틸리티(Logging Utility), 평가 메커니즘(Evaluation Mechanism)은 독립적인 구성 요소로 구현할 수 있다. 명확하게 정의된 인터페이스를 통해 이러한 구성 요소를 결합하면 과도한 상속 계층 구조(Inheritance Hierarchy)를 줄일 수 있으며, 알고리즘 구현이 핵심적인 수학적 연산에 집중할 수 있도록 한다.

계산 요구사항(Computational Requirement)이 허용하는 범위에서는 프레임워크 독립성(Framework Independence)을 유지해야 한다. 고전적 테이블 기반 강화학습 알고리즘(Classical Tabular Reinforcement Learning Algorithm)은 Python과 NumPy를 활용할 수 있으며, 신경망 기반 함수 근사기(Neural Function Approximator)는 PyTorch를 기본 구현 프레임워크(Primary Implementation Framework)로 사용할 수 있다. 공통 에이전트 코어는 프레임워크별 연산(Framework-Specific Operation)을 일반적인 환경 상호작용, 구성 관리(Configuration Management), 경험 처리, 평가 책임으로부터 분리해야 한다.

모듈형 소프트웨어 아키텍처(Modular Software Architecture)의 장점에도 불구하고, 교육용 구현(Educational Implementation)은 독립적으로 실행하고 이해할 수 있어야 한다. 따라서 본 시리즈에서는 각각의 알고리즘과 환경 조합을 하나의 독립 실행형 소스 파일(Self-Contained Source File)로 배포하는 규약(Convention)을 확립한다. 독자는 수많은 외부 프로젝트 모듈(External Project Module)을 탐색하거나 여러 소스 파일 사이의 숨겨진 의존성(Hidden Dependency)을 재구성하지 않고도 전체 실행 프로세스(Execution Process)를 확인할 수 있다.

소스 코드 생성기(Source Code Generator)는 재사용 가능한 코드 블록(Reusable Code Block)을 개별 독립 실행형 구현 파일(Standalone Implementation File)로 조립할 수 있다. 공통 구성 요소에는 구성 처리(Configuration Handling), 환경 초기화(Environment Initialization), 난수 시드 관리(Random Seed Management), 에이전트 인터페이스(Agent Interface), 학습 루프(Training Loop), 평가 유틸리티(Evaluation Utility)가 포함될 수 있다. 알고리즘별 코드 블록(Algorithm-Specific Code Block)은 해당 수학적 갱신 규칙(Mathematical Update Rule)과 탐색 메커니즘을 제공하며, 환경별 코드 블록(Environment-Specific Code Block)은 필요한 관측 및 행동 처리 절차를 정의한다.

코드 생성 프로세스(Code Generation Process)는 각각의 재사용 가능한 구성 요소에 대한 단일 기준 구현(Single Authoritative Implementation)을 유지하면서 완전한 실행 가능 예제(Executable Example)를 생성해야 한다. 생성된 파일은 공개되지 않은 내부 프로젝트 모듈(Internal Project Module)을 불러올 필요가 없어야 하지만, 표준 외부 라이브러리(Standard External Library)의 사용은 허용된다. 일관된 생성 규칙(Generation Rule)은 예제 간의 불일치(Discrepancy)를 줄이고, 공통 구성 요소의 개선 사항이 지원되는 모든 알고리즘과 환경 조합에 체계적으로 반영될 수 있도록 한다.

의사코드(Pseudocode)는 강화학습의 수학적 정식화와 실행 가능한 소프트웨어(Executable Software)를 연결하는 중간 표현(Intermediate Representation)을 제공한다. 의사코드는 초기화, 환경 상호작용, 행동 선택, 경험 처리, 학습 갱신을 논리적인 실행 순서(Logical Execution Sequence)에 따라 설명해야 한다. 본 시리즈에서 확립한 의사코드 규약(Pseudocode Convention)은 줄 번호(Line Number)가 없는 간결하고 읽기 쉬운 문장을 강조하며, 독자가 프로그래밍 언어의 구문(Programming Language Syntax)보다 알고리즘의 동작(Algorithmic Behavior)에 집중할 수 있도록 한다.

실행 가능한 소스 코드(Executable Source Code)는 해당 의사코드와 동일한 논리적 순서(Logical Order)를 따라야 한다. 지정된 \`# [PC]\` 규약을 사용하는 주석(Comment)은 구현 코드 블록(Implementation Code Block)을 원래의 의사코드 문장(Pseudocode Statement)과 연결한다. 관련 알고리즘을 비교할 때에는 지정된 ◀ 표시를 사용하여 변경된 의사코드 문장을 식별한다. 이를 통해 독자는 변경되지 않은 아키텍처 구성 요소나 반복적인 구현 세부사항에 방해받지 않고 의미 있는 알고리즘 차이(Algorithmic Difference)를 파악할 수 있다.

의사코드와 소스 코드의 정합성(Pseudocode and Source Code Alignment)을 유지하려면 알고리즘이나 재사용 가능한 구성 요소가 수정될 때마다 체계적인 검증(Systematic Verification)을 수행해야 한다. 단위 테스트(Unit Test), 통제된 환경 실험(Controlled Environment Experiment), 전이 수준 디버깅(Transition-Level Debugging), 알려진 기준 해법(Reference Solution)과의 비교를 통해 수학적 의도(Mathematical Intent)와 실제 실행 동작(Executable Behavior) 사이의 불일치를 발견할 수 있다. 공통 에이전트 코어, 독립 실행형 파일 생성(Standalone File Generation), 표준화된 의사코드 규약은 함께 WG-RL-13 내에서 고전적 강화학습과 심층 강화학습 구현을 모두 지원하는 재사용 가능한 공학적 기반(Reusable Engineering Foundation)을 구축한다.

## 08.03 Choosing Benchmark Environments Gymnasium Strategy

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

벤치마크 환경 선택(Benchmark Environment Selection)은 환경의 특성이 알고리즘 동작(Algorithm Behavior), 탐색 난이도(Exploration Difficulty), 수렴(Convergence), 계산 요구사항(Computational Requirement)에 직접적인 영향을 미치므로 강화학습(Reinforcement Learning)에서 중요한 공학적 의사결정이다. 표준화된 벤치마크 전략(Standardized Benchmark Strategy)은 알고리즘 간의 의미 있는 비교를 가능하게 하며, 기초적인 의사결정 문제에서 복잡한 연속 제어(Continuous Control) 및 다중 에이전트 시스템(Multi-Agent System)으로 발전하는 단계적인 교육 경로를 제공한다.

Gymnasium은 본 시리즈 전체에서 채택하는 기본 환경 인터페이스(Primary Environment Interface)를 제공한다. 환경 초기화(Environment Initialization), 관측값 획득(Observation Retrieval), 행동 실행(Action Execution), 보상 생성(Reward Generation), 에피소드 경계(Episode Boundary)를 위한 표준화된 메커니즘은 알고리즘 구현의 일관된 기반을 구축한다. 공통 인터페이스(Common Interface)를 사용하면 환경별 공학적 오버헤드(Engineering Overhead)를 줄일 수 있으며, 개발자가 강화학습의 수학적 및 계산적 특성에 집중할 수 있도록 한다.

본 장에서 확립하는 벤치마크 환경 정책(Benchmark Environment Policy)은 Volume 10의 강화학습(Reinforcement Learning)과 Volume 30의 심층 강화학습(Deep Reinforcement Learning)에 공통으로 적용된다. 본 시리즈에서는 각각의 알고리즘에 서로 관련 없는 환경을 도입하는 대신, 신중하게 선정된 벤치마크 환경 집합을 반복적으로 활용한다. 이러한 전략은 실험의 연속성(Experimental Continuity)을 향상시키고 구현 중복(Implementation Duplication)을 줄이며, 독자가 서로 다른 학습 메커니즘이 유사한 의사결정 문제를 어떻게 해결하는지 이해할 수 있도록 한다.

FrozenLake는 테이블 기반 강화학습(Tabular Reinforcement Learning)과 기초적인 함수 근사(Function Approximation)를 위한 기본 벤치마크로 활용된다. 이 환경은 에이전트(Agent)가 위험 상태(Hazardous State)를 회피하면서 지정된 목표 지점에 도달해야 하는 이산 격자 기반 탐색 문제(Discrete Grid-Based Navigation Problem)를 나타낸다. 유한한 관측 공간(Observation Space)과 행동 공간(Action Space)은 동적 계획법(Dynamic Programming), 몬테카를로 방법(Monte Carlo Method), 시간차 학습(Temporal Difference Learning), 학습된 가치 함수와 최적 가치 함수(Optimal Value Function) 간의 직접적인 비교에 특히 적합하다.

표준화된 FrozenLake 구성은 is_slippery 매개변수를 False로 설정한 4×4 및 8×8 격자 구조(Grid Layout)를 사용한다. 이러한 구성은 결정론적 이동 동역학(Deterministic Movement Dynamics)을 확립하여 알고리즘 검증(Algorithm Verification)과 전이 수준 디버깅(Transition-Level Debugging)을 단순화한다. 작은 환경은 가치 추정(Value Estimation)과 정책 개선(Policy Improvement)에 대한 접근하기 쉬운 입문 환경을 제공하며, 큰 환경은 탐색 요구사항(Exploration Requirement)을 증가시키고 상태 공간(State Space) 확장에 따른 영향을 보여준다.

MountainCar-Discrete는 희소 보상(Sparse Reward), 탐색 과제(Exploration Challenge), 이산 행동(Discrete Action)을 활용한 순차적 의사결정(Sequential Decision-Making)을 연구하기 위한 벤치마크를 제공한다. 에이전트는 초기 상태에서 언덕 정상에 도달하기 위한 충분한 운동량(Momentum)을 확보하지 못한 차량을 제어한다. 성공적인 행동을 위해서는 양방향으로 전략적으로 이동하는 방법을 학습해야 하며, 이는 즉각적으로 유리한 행동이 반드시 최적의 장기적 결과(Optimal Long-Term Outcome)를 생성하지는 않는다는 사실을 보여준다.

MountainCar-Continuous는 동일한 물리적 문제를 연속 행동 공간(Continuous Action Space)으로 확장하여 에이전트가 사전에 정의된 이산 명령(Discrete Command) 대신 가변적인 제어 입력(Variable Control Input)을 선택할 수 있도록 한다. 이 환경은 행동 스케일링(Action Scaling), 범위가 제한된 제어 신호(Bounded Control Signal), 과제 달성과 제어 노력(Control Effort) 사이의 조정 등 기본적인 연속 제어 요구사항을 소개한다. 또한 더욱 발전된 연속 행동 강화학습 알고리즘(Continuous-Action Reinforcement Learning Algorithm)으로 전환하기 위한 접근하기 쉬운 기반을 제공한다.

CartPole은 이동 가능한 카트에 연결된 막대의 균형을 유지하기 위해 에이전트가 이산적인 수평 힘(Discrete Horizontal Force)을 가하는 저차원 제어 벤치마크(Low-Dimensional Control Benchmark)이다. 간결한 관측 공간은 카트 위치(Cart Position), 카트 속도(Cart Velocity), 막대 각도(Pole Angle), 각속도(Angular Velocity)를 포함한다. 이러한 해석 가능한 물리적 변수(Interpretable Physical Variable)는 CartPole을 함수 근사(Function Approximation), 학습 안정성(Learning Stability), 기본적인 피드백 제어 동작(Feedback Control Behavior)을 평가하는 데 특히 유용하게 만든다.

CartPole은 학습된 월드 모델(Learned World Model)의 초기 정상 동작 검증(Sanity Check)을 위한 환경으로도 활용된다. 비교적 단순한 물리적 동역학(Physical Dynamics)을 통해 개발자는 예측된 상태 전이(Predicted State Transition)를 실제 환경 관측값과 비교할 수 있다. 고차원 관측값(Higher-Dimensional Observation)이나 더욱 복잡한 물리적 상호작용을 포함하는 환경에 유사한 기술을 적용하기 전에 예측 정확도(Prediction Accuracy), 다단계 롤아웃 안정성(Multi-Step Rollout Stability), 누적 모델링 오차(Accumulated Modeling Error)를 연구할 수 있다.

MuJoCo 환경은 벤치마크 전략을 물리 기반 연속 제어(Physics-Based Continuous Control)로 확장한다. InvertedPendulum은 연속적인 힘의 적용(Continuous Force Application)과 안정화(Stabilization)를 포함하는 비교적 간결한 제어 문제를 제공하며, HalfCheetah는 여러 개의 제어 가능한 관절(Controllable Joint)을 갖는 다관절 이동(Articulated Locomotion)을 도입한다. 이러한 환경은 제어 복잡성(Control Complexity)이 증가하는 조건에서 연속 행동 정책(Continuous-Action Policy), 학습된 동역학(Learned Dynamics), 궤적 최적화(Trajectory Optimization), 모델 기반 강화학습(Model-Based Reinforcement Learning)을 단계적으로 연구할 수 있도록 지원한다.

HalfCheetah는 고차원 연속 제어(Higher-Dimensional Continuous Control)와 관련된 계산 및 샘플 효율성(Sample Efficiency) 문제를 연구하는 데 특히 유용하다. 다관절 신체(Articulated Body)는 효과적인 이동을 생성하기 위해 여러 관절에 걸친 조정된 행동(Coordinated Action)을 필요로 한다. 학습된 환경 모델(Learned Environmental Model)은 미래의 물리적 상태를 예측할 수 있으며, 계획 메커니즘(Planning Mechanism)은 후보 행동 시퀀스(Candidate Action Sequence)를 평가할 수 있다. 이를 통해 모델 예측 제어(Model Predictive Control, MPC)와 고급 월드 모델(Advanced World Model)을 연구하기 위한 실용적인 기반을 제공한다.

Breakout은 고차원 시각적 관측값(High-Dimensional Visual Observation)과 이산 행동(Discrete Action)을 활용하는 강화학습을 도입한다. 간결한 수치적 상태 벡터(Numerical State Vector)를 제공하는 벤치마크와 달리, 이미지 기반 Breakout 구성에서는 에이전트가 렌더링된 프레임(Rendered Frame)으로부터 의미 있는 정보를 추출해야 한다. 시각적 표현 학습(Visual Representation Learning), 시간적 특징 추출(Temporal Feature Extraction), 행동 선택(Action Selection), 보상 기반 최적화(Reward-Driven Optimization)는 게임 환경 내에서 효과적인 행동을 생성하기 위해 함께 동작해야 한다.

Breakout은 시각적 월드 모델(Visual World Model)과 공동 임베딩 예측 아키텍처(Joint Embedding Predictive Architecture, JEPA)를 위한 벤치마크도 제공한다. 이러한 접근 방식은 모든 미래 관측값을 픽셀 수준(Pixel Level)에서 직접 재구성하지 않고도 환경 동역학(Environmental Dynamics)의 예측 표현(Predictive Representation)을 연구할 수 있도록 한다. 시각 정보에 기반한 학습 시스템(Visually Grounded Learning System)을 평가할 때 프레임 전처리(Frame Preprocessing), 시간적 맥락(Temporal Context), 잠재 표현 품질(Latent Representation Quality), 예측 일관성(Prediction Consistency)은 중요한 공학적 고려사항이 된다.

MPE2 simple_spread 환경은 벤치마크 전략을 다중 에이전트 강화학습(Multi-Agent Reinforcement Learning)으로 확장한다. 여러 에이전트는 다른 에이전트와의 상호작용을 고려하면서 분산된 랜드마크(Distributed Landmark)를 점유하기 위해 이동을 조정해야 한다. 이 환경은 협력적 의사결정(Cooperative Decision-Making), 분산형 관측(Decentralized Observation), 공동 행동 결과(Joint Behavioral Outcome), 여러 에이전트의 동시 학습으로 발생하는 비정상성(Non-Stationarity)을 도입하며, 분산 지능(Distributed Intelligence)과 협조 메커니즘(Coordination Mechanism)을 연구하기 위한 기반을 제공한다.

일관된 벤치마킹(Consistent Benchmarking)을 위해서는 환경 식별자(Environment Identifier), 소프트웨어 버전(Software Version), 관측 변환(Observation Transformation), 행동 표현(Action Representation), 보상 정의(Reward Definition), 에피소드 제한(Episode Limit), 난수 시드(Random Seed)를 명시적으로 문서화해야 한다. 환경별 예외(Environment-Specific Exception)는 기존에 확립된 구성을 암묵적으로 변경하는 대신 명확하게 식별되어야 한다. 본 시리즈는 FrozenLake, MountainCar, CartPole, MuJoCo, Breakout, MPE2 simple_spread를 반복적으로 활용함으로써 점차 발전하는 강화학습 아키텍처를 평가하기 위한 일관된 실험 기반(Coherent Experimental Foundation)을 구축한다.

## 08.04 Experience Buffer [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

경험 버퍼(Experience Buffer)는 에이전트(Agent)와 환경(Environment) 사이의 상호작용을 통해 생성되는 정보를 수집, 저장, 구성 및 검색하는 강화학습(Reinforcement Learning)의 핵심 데이터 관리 구성 요소(Data Management Component)이다. 기존의 기계학습 데이터세트(Machine Learning Dataset)와 달리 강화학습 경험은 지속적으로 변화하는 행동 정책(Behavioral Policy)에 의해 생성된다. 따라서 효과적인 경험 관리(Experience Management)는 학습 안정성(Learning Stability), 샘플 효율성(Sample Efficiency), 계산 성능(Computational Performance)에 직접적인 영향을 미친다.

경험의 기본 단위는 관측값(Observation), 선택된 행동(Selected Action), 획득한 보상(Received Reward), 다음 관측값(Subsequent Observation) 사이의 관계를 나타내는 전이(Transition)이다. 현대적인 강화학습 구현에서는 종료(Terminated) 및 절단(Truncated) 지표도 함께 보존한다. 이러한 요소는 개별 상호작용을 재구성하고, 학습 목표값(Learning Target)을 계산하며, 누적 반환값(Cumulative Return)을 추정하고, 자연스러운 에피소드 종료(Episode Completion)와 외부에서 부과된 에피소드 경계(Episode Boundary)를 구분하는 데 필요한 정보를 제공한다.

경험 버퍼는 전이가 수집되고 활용되는 방식에 따라 다양한 학습 메커니즘(Learning Mechanism)을 지원할 수 있다. 온라인 시간차 학습(Online Temporal Difference Learning)은 지속적인 저장 공간(Persistent Storage) 없이 개별 전이를 즉시 처리할 수 있다. 몬테카를로 방법(Monte Carlo Method)은 일반적으로 반환값(Return)을 계산하기 전에 완전한 에피소드를 축적한다. 더욱 발전된 알고리즘은 과거 전이를 재현 버퍼(Replay Buffer)에 보존하여 이전에 수집된 경험이 여러 번의 학습 갱신(Learning Update)에 기여할 수 있도록 한다.

궤적 버퍼(Trajectory Buffer)는 하나의 에피소드 또는 정의된 롤아웃 기간(Rollout Period) 동안 생성된 상호작용을 시간 순서에 따라 저장한다. 시간적 관계(Temporal Relationship)를 보존하는 것은 할인 반환값(Discounted Return), 다단계 학습 목표값(Multi-Step Learning Target), 기타 시퀀스 의존적 수량(Sequence-Dependent Quantity)을 계산하는 데 필수적이다. 궤적 버퍼는 몬테카를로 방법, 다단계 시간차 학습(Multi-Step Temporal Difference Learning), 최근 행동 정책에 의해 생성된 경험을 필요로 하는 온정책 알고리즘(On-Policy Algorithm)에 특히 유용하다.

경험 재현 버퍼(Experience Replay Buffer)는 학습 과정에서 과거 전이를 반복적으로 샘플링할 수 있도록 기존의 경험 저장 방식을 확장한다. 무작위 샘플링(Random Sampling)은 연속적인 환경 상호작용 사이의 시간적 상관관계(Temporal Correlation)를 감소시키고 함수 근사(Function Approximation)의 안정성을 향상시킬 수 있다. 또한 경험 재현(Experience Replay)은 모든 학습 갱신마다 추가적인 환경 상호작용을 요구하지 않고 이전에 수집된 데이터로부터 여러 번의 학습 갱신을 수행할 수 있도록 하여 샘플 효율성을 향상시킨다.

재현 버퍼는 현재 목표 정책(Target Policy)과 다른 정책에 의해 생성된 경험으로부터 학습할 수 있는 오프정책 강화학습 알고리즘(Off-Policy Reinforcement Learning Algorithm)과 특히 높은 호환성을 갖는다. Q-학습(Q-Learning)은 이러한 차이를 보여주는 대표적인 고전적 사례이다. 그러나 정책 간의 차이를 고려하기 위한 적절한 보정 메커니즘(Correction Mechanism)이나 알고리즘별 절차(Algorithm-Specific Procedure)가 도입되지 않는 한, 과거 경험의 제한 없는 재사용은 일반적인 온정책 학습 방법(On-Policy Learning Method)에 적합하지 않다.

버퍼 용량(Buffer Capacity)은 학습 시스템 내부에 보존되는 과거 경험(Historical Experience)의 최대량을 결정한다. 작은 버퍼는 충분한 행동 다양성(Behavioral Diversity)을 제공하지 못할 수 있으며, 지나치게 큰 버퍼는 메모리 소비량(Memory Consumption)을 증가시키고 오래된 경험(Outdated Experience)을 보존할 수 있다. 버퍼 용량을 선택할 때에는 환경 복잡성(Environmental Complexity), 관측 차원(Observation Dimensionality), 정책 변화(Policy Evolution), 계산 자원(Computational Resource), 경험 수집과 학습 갱신 사이의 예상 관계를 고려해야 한다.

순환 버퍼(Circular Buffer)는 고정 용량 경험 저장소(Fixed-Capacity Experience Storage)를 관리하기 위한 효율적인 메커니즘을 제공한다. 새로운 전이는 할당된 용량에 도달할 때까지 순차적으로 삽입되며, 이후에는 새롭게 유입되는 경험이 가장 오래된 저장 항목을 대체한다. 이러한 구조는 반복적인 메모리 할당(Memory Allocation)과 비용이 많이 드는 데이터 이동(Data Movement)을 방지하면서 학습 과정에서 샘플링하기에 적합한 과거 상호작용 집합을 지속적으로 갱신하고 유지한다.

균등 무작위 샘플링(Uniform Random Sampling)은 재현 버퍼로부터 경험을 검색하기 위한 간단한 기준 방법(Baseline Method)을 제공한다. 저장된 각각의 전이는 동일한 선택 확률(Selection Probability)을 가지므로 미니배치(Mini-Batch)는 서로 다른 시점에 수집된 상호작용을 포함할 수 있다. 샘플링은 충분한 경험이 축적된 이후에 시작해야 하며, 선택된 배치 크기(Batch Size)는 학습 알고리즘, 사용 가능한 계산 자원, 학습 데이터의 예상 통계적 특성(Statistical Property)을 반영해야 한다.

더욱 발전된 샘플링 전략(Sampling Strategy)은 저장된 경험에 서로 다른 검색 확률(Retrieval Probability)을 할당할 수 있다. 예를 들어 우선순위 경험 재현(Prioritized Experience Replay)은 잠재적인 학습 중요도(Learning Significance)를 나타내는 지표로 시간차 오차(Temporal Difference Error)를 빈번하게 활용한다. 우선순위 지정(Prioritization)은 학습 효율성(Learning Efficiency)을 향상시킬 수 있지만, 샘플링 분포(Sampling Distribution)를 변경하고 추정 편향(Estimation Bias)을 발생시킬 수 있다. 따라서 중요도 샘플링 보정(Importance Sampling Correction)과 우선순위 관리 메커니즘(Priority Management Mechanism)은 이러한 구현에서 중요한 고려사항이다.

전이를 저장할 때 종료(Terminated) 및 절단(Truncated) 지표를 올바르게 처리하는 것은 필수적이다. 종료된 전이(Terminated Transition)는 환경에서 정의한 실제 종료 조건(Terminal Condition)을 나타내는 반면, 절단된 전이(Truncated Transition)는 일반적으로 시간 제한(Time Limit)과 같이 외부에서 부과된 중단(Interruption)을 나타낸다. 이러한 지표를 개별적으로 보존하면 학습 알고리즘이 부트스트래핑(Bootstrapping)을 계속 수행해야 하는지 판단할 수 있으며, 모든 에피소드 경계를 종료 상태로 처리함으로써 발생하는 잘못된 가치 목표값(Value Target)을 방지할 수 있다.

경험 버퍼 구현은 데이터 유형(Data Type), 관측 형태(Observation Shape), 행동 표현(Action Representation), 전이 일관성(Transition Consistency)도 보존해야 한다. 이산 행동(Discrete Action)은 정수 식별자(Integer Identifier)로 저장할 수 있지만, 연속 행동(Continuous Action)은 수치 벡터(Numerical Vector)를 필요로 한다. 이미지 기반 관측값(Image-Based Observation)은 저차원 상태 표현(Low-Dimensional State Representation)과 비교하여 메모리 요구사항(Memory Requirement)을 크게 증가시킬 수 있다. 사전 할당된 수치 배열(Preallocated Numerical Array)과 적절한 저장 형식(Storage Format)은 메모리 효율성(Memory Efficiency)을 향상시키고 불필요한 데이터 변환 오버헤드(Data Conversion Overhead)를 줄일 수 있다.

공통 에이전트 아키텍처(Common Agent Architecture) 내에서 경험 관리는 환경 상호작용(Environment Interaction) 및 알고리즘별 학습 규칙(Algorithm-Specific Learning Rule)으로부터 논리적으로 독립되어야 한다. 재사용 가능한 버퍼 인터페이스(Reusable Buffer Interface)는 전이 삽입(Transition Insertion), 샘플 검색(Sample Retrieval), 저장 데이터의 가용성 확인(Storage Availability Check), 내부 상태 초기화(Internal State Reset)를 위한 연산을 제공할 수 있다. 알고리즘별 확장(Algorithm-Specific Extension)은 관련 없는 학습 구성 요소를 재설계하지 않고도 완전한 궤적(Complete Trajectory), 다단계 시퀀스(Multi-Step Sequence), 샘플링 우선순위(Sampling Priority), 추가 메타데이터(Metadata)를 지원할 수 있다.

경험 버퍼의 정확성(Experience Buffer Correctness)은 완전한 학습 루프(Training Loop)에 통합하기 전에 통제된 테스트(Controlled Test)를 통해 검증되어야 한다. 주요 검증 항목에는 전이 순서(Transition Ordering), 용량 제한(Capacity Limit), 순환 교체 동작(Circular Replacement Behavior), 샘플링 유효성(Sampling Validity), 에피소드 경계 보존(Episode Boundary Preservation), 통제된 난수 시드(Random Seed)를 활용한 재현성(Reproducibility)이 포함된다. 다단계 경험 처리(Multi-Step Experience Processing)는 의도하지 않은 시퀀스가 에피소드 경계를 넘어 연결되는 현상도 방지해야 하며, 그렇지 않으면 수학적으로 유효하지 않은 학습 목표값이 생성될 수 있다.

본 장에서 확립한 경험 버퍼 아키텍처(Experience Buffer Architecture)는 고전적 강화학습(Classical Reinforcement Learning)과 심층 강화학습(Deep Reinforcement Learning)을 모두 지원하는 재사용 가능한 공학적 기반(Reusable Engineering Foundation)을 제공한다. WG-RL-13 내의 구현은 독립 실행형 소스 파일 규약(Standalone Source File Convention)을 따르고 의사코드(Pseudocode)와 실행 가능한 코드(Executable Code) 사이의 정합성(Alignment)을 유지해야 한다. 경험 수집(Experience Collection), 저장(Storage), 샘플링(Sampling), 학습(Learning)의 책임을 분리함으로써 이러한 아키텍처는 신뢰성 있는 실험(Reliable Experimentation)과 Volume 30에서 소개하는 고급 경험 재현 메커니즘(Advanced Replay Mechanism)으로의 단계적인 확장을 지원한다.

## 08.05 Training Loop Design [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

학습 루프(Training Loop)는 에이전트(Agent), 환경(Environment), 경험 관리 구성 요소(Experience Management Component), 학습 알고리즘(Learning Algorithm) 사이의 상호작용을 조정하는 강화학습 시스템(Reinforcement Learning System)의 핵심 실행 메커니즘(Central Execution Mechanism)이다. 기존의 지도학습(Supervised Learning)과 달리 강화학습은 환경과의 상호작용을 통해 학습 데이터(Training Data)를 지속적으로 생성한다. 잘 설계된 학습 루프는 경험 수집(Experience Collection), 정책 개선(Policy Improvement), 성능 평가(Performance Evaluation)가 일관되게 수행되도록 보장한다.

학습은 환경, 에이전트, 구성 매개변수(Configuration Parameter), 난수 생성기(Random Number Generator)를 초기화하는 것부터 시작한다. 환경은 관측 공간(Observation Space)과 행동 공간(Action Space)을 정의하며, 에이전트는 선택된 알고리즘에 필요한 내부 표현(Internal Representation)을 구축한다. 초기화(Initialization) 과정에서는 탐색 매개변수(Exploration Parameter), 학습률(Learning Rate), 할인율(Discount Factor), 필요한 경우 경험 버퍼(Experience Buffer), 최대 에피소드 수 또는 환경 상호작용 횟수도 설정해야 한다.

각 에피소드(Episode)가 시작될 때 환경을 초기화하여 초기 관측값(Initial Observation)과 관련 보조 정보(Auxiliary Information)를 획득한다. 누적 보상(Cumulative Reward), 상호작용 횟수(Interaction Count), 임시 궤적 저장소(Temporary Trajectory Storage)를 포함하는 에피소드별 변수(Episode-Specific Variable)는 지속적으로 유지되는 학습 매개변수(Persistent Learning Parameter)와 독립적으로 초기화된다. 이러한 구분은 이전에 획득한 지식이나 학습된 정책 표현(Learned Policy Representation)을 의도하지 않게 제거하지 않으면서 환경 상태를 올바르게 초기화하도록 보장한다.

각 상호작용 단계(Interaction Step)에서 에이전트는 현재의 행동 정책(Behavioral Policy)과 탐색 전략(Exploration Strategy)에 따라 행동을 선택한다. 선택된 행동은 환경 인터페이스(Environment Interface)를 통해 실행되며, 환경은 다음 관측값(Subsequent Observation), 보상(Reward), 종료 지표(Termination Indicator), 절단 지표(Truncation Indicator), 보조 정보를 반환한다. 이러한 결과는 학습 갱신(Learning Update), 경험 저장(Experience Storage), 성능 모니터링(Performance Monitoring)에 필요한 기본 전이 데이터(Transition Data)를 구성한다.

학습 갱신 시점(Learning Update Timing)은 선택된 강화학습 알고리즘의 수학적 특성(Mathematical Characteristic)에 따라 달라진다. 시간차 학습(Temporal Difference Learning)은 일반적으로 개별 전이 이후에 추정값을 갱신하지만, 몬테카를로 방법(Monte Carlo Method)은 일반적으로 에피소드가 완료될 때까지 기다린다. 경험 재현 기반 알고리즘(Experience Replay-Based Algorithm)은 충분한 전이를 수집한 이후 여러 번의 갱신을 수행할 수 있으며, 모델 기반 방법(Model-Based Method)은 추가적인 계획 연산(Planning Operation)을 통합할 수 있다.

학습 루프 설계(Training Loop Design)는 환경 상호작용 빈도(Environmental Interaction Frequency)와 학습 갱신 빈도(Learning Update Frequency)를 구분해야 한다. 일부 알고리즘은 각각의 상호작용에 대해 한 번의 학습 갱신을 수행하지만, 다른 알고리즘은 내부 표현을 갱신하기 전에 여러 전이를 수집한다. 이러한 빈도를 분리하면 개발자는 기본적인 환경 상호작용 인터페이스를 수정하지 않고도 계산 작업 부하(Computational Workload), 경험 재사용(Experience Reuse), 샘플 효율성(Sample Efficiency)을 제어할 수 있다.

탐색 스케줄링(Exploration Scheduling)은 학습 루프의 또 다른 중요한 책임이다. 입실론 탐욕 탐색(Epsilon-Greedy Exploration)의 입실론(Epsilon)과 같은 매개변수는 학습이 진행됨에 따라 점진적으로 감소할 수 있으며, 이를 통해 에이전트는 탐색적 행동(Exploratory Behavior)에서 획득한 지식을 더욱 적극적으로 활용하는 활용(Exploitation) 중심의 행동으로 전환할 수 있다. 일관되고 재현 가능한 실험 동작(Reproducible Experimental Behavior)을 보장하기 위해 탐색 일정(Exploration Schedule)은 명시적으로 정의되고 에피소드 횟수 또는 상호작용 단계와 연계되어야 한다.

Gymnasium은 에피소드가 종료되는 서로 다른 이유를 표현하기 위해 종료(Terminated) 지표와 절단(Truncated) 지표를 구분한다. 종료(Termination)는 목표 달성이나 실패 상태 진입과 같이 기본 의사결정 문제(Underlying Decision-Making Problem)에서 정의한 종료 조건(Terminal Condition)에 환경이 도달했을 때 발생한다. 절단(Truncation)은 과제의 종료 동역학(Terminal Dynamics)에 포함되지 않는 사전 정의된 상호작용 제한(Interaction Limit)과 같은 외부 조건(External Condition)에 의해 에피소드가 중단될 때 발생한다.

이러한 구분은 부트스트래핑 기반 학습 목표값(Bootstrapped Learning Target)을 계산할 때 특히 중요하다. 전이가 실제 종료 상태(Genuine Terminal State)에 도달하면 학습 목표값은 일반적으로 이후 상태의 추정 가치(Estimated Value)를 제외한다. 그러나 외부 시간 제한(External Time Limit)에 따른 절단으로 에피소드가 종료되는 경우에는 기본 의사결정 과정(Underlying Decision-Making Process)이 여전히 유효할 수 있다. 따라서 부트스트래핑(Bootstrapping)을 적용할 수 있는 경우 학습 목표값은 다음 관측값의 추정 가치를 유지해야 한다.

학습 루프는 종료 또는 절단 중 하나라도 발생하면 현재 에피소드를 종료해야 하지만, 부트스트랩 마스크(Bootstrap Mask)는 두 지표를 결합한 값이 아니라 종료 지표(Termination Indicator)에 따라 결정되어야 한다. 환경을 초기화하기 전에 실제 최종 관측값(Actual Final Observation)을 보존해야 한다. 에피소드 완료(Episode Completion)와 수학적 종료(Mathematical Termination)를 혼동하면 체계적인 추정 오차(Systematic Estimation Error)가 발생할 수 있으며, 강화학습 알고리즘이 정확한 가치 함수(Value Function)를 획득하는 것을 방해할 수 있다.

성능 모니터링(Performance Monitoring)은 에피소드 반환값(Episode Return), 에피소드 길이(Episode Length), 환경 상호작용 횟수(Environmental Interaction Count), 학습 갱신 횟수(Learning Update Count), 탐색 매개변수(Exploration Parameter), 관련 학습 오차(Learning Error)를 기록해야 한다. 이러한 측정값은 학습 동작(Training Behavior)에 대한 상호 보완적인 관점을 제공한다. 특히 탐색이 계속 활성화되어 있거나 환경의 무작위성(Environmental Randomness)이 개별 에피소드 사이에 상당한 변동을 발생시키는 경우, 보상의 증가만으로는 안정적인 학습(Stable Learning)을 입증할 수 없다.

가장 최근에 완료된 100개의 에피소드를 기준으로 계산한 이동 평균(Moving Average)은 본 시리즈 전체에서 표준화된 수렴 판단 메커니즘(Standardized Convergence Judgment Mechanism)을 제공한다. 이러한 이동 평균을 벤치마크 환경에 설정된 보상 임계값(Reward Threshold, \`reward_threshold\`)과 비교하면 과제 달성(Task Achievement)에 대한 일관된 운영적 판단(Operational Judgment)이 가능하다. 환경에서 보상 임계값을 정의하지 않는 경우에는 명시적인 과제별 성능 기준(Task-Specific Performance Criterion)을 학습 시작 전에 확립하고 문서화해야 한다.

사전에 정의된 보상 임계값에 도달했다는 것은 에이전트가 운영적 성능 기준(Operational Performance Criterion)을 충족했다는 의미이지만, 반드시 수학적 수렴(Mathematical Convergence)이나 정책 최적성(Policy Optimality)을 입증하는 것은 아니다. 추가적인 고려사항에는 성능 안정성(Performance Stability), 에피소드 간 변동성(Variability), 난수 시드(Random Seed)에 대한 민감도(Sensitivity), 지속적인 성능 개선(Continued Improvement)이 포함된다. 따라서 학습 종료 조건(Training Termination Condition)은 성공적인 과제 완료와 계산 예산 소진(Computational Budget Exhaustion), 수치적 불안정성(Numerical Instability)을 구분해야 한다.

독립 평가(Independent Evaluation)는 명확하게 정의된 평가 정책(Evaluation Policy)을 사용하여 학습 과정과 분리된 상태에서 수행해야 한다. 학습 갱신은 비활성화되어야 하며, 탐색은 알고리즘의 평가 요구사항(Evaluation Requirement)에 따라 제거하거나 통제해야 한다. 여러 평가 에피소드(Evaluation Episode)와 독립적인 난수 시드를 활용하면 더욱 신뢰할 수 있는 성능 추정값(Performance Estimate)을 확보할 수 있으며, 평균 반환값(Average Return), 표준편차(Standard Deviation), 과제 성공률(Task Success Rate)은 학습된 정책(Learned Policy)의 특성을 파악하는 데 도움을 준다.

WG-RL-13 내에서 확립한 학습 루프 아키텍처(Training Loop Architecture)는 본 시리즈 전체에서 소개하는 벤치마크 환경(Benchmark Environment)과 알고리즘 사이의 일관성(Consistency)을 유지해야 한다. 각각의 알고리즘과 환경 조합은 독립 실행형 소스 파일 규약(Standalone Source File Convention)을 따르고 의사코드(Pseudocode)와 실행 가능한 코드(Executable Code) 사이의 정합성(Alignment)을 유지해야 한다. 올바른 에피소드 경계 처리(Episode Boundary Handling), 표준화된 수렴 판단(Standardized Convergence Judgment), 독립 평가(Independent Evaluation)는 이후의 강화학습 구현을 위한 신뢰성 있는 공학적 기반(Reliable Engineering Foundation)을 구축한다.

## 08.06 Reproducibility Seeding and Debugging

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

재현성(Reproducibility)은 실험 결과가 환경 초기화(Environment Initialization), 탐색(Exploration), 매개변수 초기화(Parameter Initialization), 경험 샘플링(Experience Sampling)을 포함한 수많은 확률적 과정(Stochastic Process)에 의존하기 때문에 강화학습(Reinforcement Learning)의 핵심 공학적 요구사항(Engineering Requirement)이다. 동일한 알고리즘 구현이라도 독립적인 실행 과정에서 상당히 다른 학습 궤적(Learning Trajectory)을 생성할 수 있다. 재현 가능한 실험(Reproducible Experimentation)은 신뢰성 있는 비교, 체계적인 디버깅(Systematic Debugging), 의미 있는 과학적 결론(Scientific Conclusion)을 도출할 수 있도록 한다.

난수 시드 관리(Random Seed Management)는 강화학습 시스템 전체에서 확률적 연산(Stochastic Operation)을 위한 통제된 초기 조건(Controlled Initial Condition)을 확립한다. 난수 시드(Random Seed)는 의사 난수 생성기(Pseudorandom Number Generator)의 초기 상태(Initial State)를 결정하며, 호환되는 실행 조건에서 동일한 난수 시퀀스(Random Number Sequence)를 재현할 수 있도록 한다. 그러나 서로 다른 소프트웨어 라이브러리(Software Library)와 환경 구성 요소(Environmental Component)가 독립적인 난수 생성기를 유지할 수 있으므로 일반적으로 단일 난수 시드를 설정하는 것만으로는 충분하지 않다.

포괄적인 시드 설정 전략(Comprehensive Seeding Strategy)은 Python, NumPy, PyTorch 및 선택된 벤치마크 환경(Benchmark Environment) 전체에서 난수 생성(Random Number Generation)을 조정해야 한다. TensorFlow 또는 JAX 구현이 도입되는 경우에는 프레임워크별 난수 생성기(Framework-Specific Random Number Generator)도 초기화해야 한다. 환경 초기화와 행동 공간 샘플링(Action Space Sampling)은 프레임워크 수준의 시드 설정(Framework-Level Seed Setting)에 의해 자동으로 제어되지 않는 독립적인 난수 상태(Random State)를 활용할 수 있으므로 특별한 주의가 필요하다.

Gymnasium은 환경 초기화(Environment Reset) 과정에서 제공되는 시드 매개변수(Seed Parameter)를 통해 재현 가능한 환경 초기화를 지원한다. 최초 초기화에서는 원하는 난수 상태를 설정해야 하며, 이후의 에피소드 초기화(Episode Reset)에서는 일반적으로 난수 시퀀스가 자연스럽게 진행되도록 해야 한다. 모든 에피소드에서 동일한 시드를 반복적으로 적용하면 의도하지 않게 동일한 시작 조건(Starting Condition)이 재현되고, 경험 다양성(Experience Diversity)이 감소하며, 학습의 통계적 특성(Statistical Characteristic)이 왜곡될 수 있다.

강화학습 알고리즘이 GPU 가속(GPU Acceleration)과 병렬 계산(Parallel Computation)을 활용하는 경우, 결정론적 실행(Deterministic Execution)을 위해 추가적인 고려사항이 필요하다. 일부 수치 연산(Numerical Operation)은 비동기 실행(Asynchronous Execution), 병렬 축소 연산 순서(Parallel Reduction Ordering), 하드웨어별 구현(Hardware-Specific Implementation)으로 인해 비결정론적 결과(Nondeterministic Result)를 생성할 수 있다. 결정론적 프레임워크 설정(Deterministic Framework Setting)은 이러한 변동을 줄일 수 있지만, 계산 오버헤드(Computational Overhead)를 발생시키거나 특정 연산의 사용 가능성을 제한할 수 있다.

재현성을 확보하기 위해서는 실험 구성(Experimental Configuration)에 대한 포괄적인 문서화(Comprehensive Documentation)도 필요하다. 알고리즘 식별자(Algorithm Identifier), 환경 버전(Environment Version), 학습률(Learning Rate), 할인율(Discount Factor), 탐색 일정(Exploration Schedule), 신경망 아키텍처(Network Architecture), 버퍼 용량(Buffer Capacity), 학습 예산(Training Budget), 난수 시드를 체계적으로 기록해야 한다. 소프트웨어 의존성(Software Dependency), 하드웨어 사양(Hardware Specification), 소스 코드 리비전(Source Code Revision)은 실험 실행 사이의 차이를 식별하기 위한 추가적인 맥락을 제공한다.

강화학습 시스템의 디버깅(Debugging)은 복잡한 벤치마크로 진행하기 전에 단순하고 통제된 환경(Controlled Environment)에서 시작해야 한다. 결정론적 FrozenLake 구성(Deterministic FrozenLake Configuration)은 상태 전이(State Transition), 보상 할당(Reward Assignment), 가치 갱신(Value Update), 정책 동작(Policy Behavior)을 검사하는 데 특히 유용한 조건을 제공한다. 동적 계획법(Dynamic Programming)을 통해 획득한 알려진 기준 해법(Reference Solution)은 예상되는 수학적 동작(Mathematical Behavior)과 실제 구현 결과(Implementation Result) 사이의 불일치를 식별하는 데 도움을 줄 수 있다.

전이 수준 디버깅(Transition-Level Debugging)은 개별 관측값(Observation), 행동(Action), 보상(Reward), 다음 관측값(Subsequent Observation), 에피소드 경계 지표(Episode Boundary Indicator)를 검사하는 과정을 포함한다. 가능한 경우 학습 목표값(Learning Target)과 갱신된 가치 추정값(Updated Value Estimate)을 수동으로 계산한 기준값(Reference Value)과 비교하여 검사해야 한다. 종료 및 절단 처리(Termination and Truncation Handling), 할인율 적용(Discount Factor Application), 행동 인덱싱(Action Indexing), 부트스트래핑(Bootstrapping)의 오류는 명확한 오류 신호 없이 학습을 왜곡할 수 있으므로 특별한 주의가 필요하다.

체계적인 로깅(Systematic Logging)은 학습 과정에서 강화학습 알고리즘의 내부 동작(Internal Behavior)에 대한 가시성(Visibility)을 제공한다. 에피소드 반환값(Episode Return), 상호작용 횟수(Interaction Count), 탐색 매개변수(Exploration Parameter), 시간차 오차(Temporal Difference Error), 손실값(Loss Value), 기울기 통계(Gradient Statistics)는 비정상적인 학습 패턴(Abnormal Learning Pattern)을 발견하는 데 활용될 수 있다. 예상하지 못한 수치값(Numerical Value), 불안정한 기울기(Unstable Gradient), 정체된 정책(Stagnant Policy), 갑작스러운 성능 저하(Performance Degradation)가 발생하면 즉각적이고 임의적인 하이퍼파라미터 조정(Hyperparameter Adjustment)보다 문제에 초점을 맞춘 조사를 수행해야 한다.

신뢰성 있는 디버깅(Reliable Debugging)은 구현 결함(Implementation Defect)을 알고리즘의 한계(Algorithmic Limitation) 및 확률적 성능 변동(Stochastic Performance Variation)과 구분해야 한다. 실패한 학습 실행(Training Run)이 반드시 잘못된 알고리즘을 의미하는 것은 아니며, 성공적인 실행 역시 구현의 정확성(Implementation Correctness)을 보장하지는 않는다. 한 번에 하나의 변수만 변경하는 통제 실험(Controlled Experiment)을 단위 테스트(Unit Test) 및 기준 구현(Reference Implementation)과 결합하면 예상하지 못한 동작의 근본 원인(Underlying Cause)을 분리하고 식별하는 데 도움이 된다.

실험 대기열(Experiment Queue)은 사전에 정의된 구성에 따라 여러 강화학습 실험을 조직화하기 위한 구조화된 메커니즘(Structured Mechanism)을 제공한다. 대기열에 등록된 각각의 실험은 알고리즘, 벤치마크 환경, 난수 시드, 하이퍼파라미터(Hyperparameter), 학습 예산, 평가 프로토콜(Evaluation Protocol), 출력 위치(Output Location)를 명시해야 한다. 이러한 조직화는 반복적인 수동 구성(Manual Configuration)이나 일관되지 않은 개입(Inconsistent Intervention)을 요구하지 않고도 독립적인 실험(Independent Experiment)을 체계적으로 실행할 수 있도록 한다.

실험 대기열 관리(Experiment Queue Management)는 실행 상태(Execution Status), 실험 식별자(Experiment Identifier), 시작 및 완료 시간(Start and Completion Time), 실패 정보(Failure Information)를 보존해야 한다. 대기 중(Pending), 실행 중(Running), 완료(Completed), 실패(Failed) 상태의 실험은 명확하게 구분되어야 하며, 이를 통해 중단된 작업 흐름(Interrupted Workflow)을 재개할 때 성공적으로 완료된 실험을 불필요하게 반복하지 않도록 해야 한다. 구성 파일(Configuration File)과 실행 로그(Execution Log)는 해당 실험 결과와 연계된 상태로 유지되어야 하며, 이를 통해 전체 실험 수명주기(Experimental Lifecycle)에 걸쳐 추적성(Traceability)을 확보할 수 있다.

결과 테이블(Result Table)은 알고리즘, 환경, 구성, 난수 시드 전반에 걸친 실험 결과(Experimental Outcome)의 표준화된 표현(Standardized Representation)을 제공한다. 관련 측정 항목에는 최종 평가 반환값(Final Evaluation Return), 과제 성공률(Task Success Rate), 환경 상호작용 횟수(Environmental Interaction Count), 학습 소요 시간(Training Duration), 수렴 임계값 달성 여부(Convergence Threshold Achievement)가 포함된다. 일관된 열 정의(Column Definition), 측정 단위(Measurement Unit), 평가 조건(Evaluation Condition)은 서로 다른 계산 조건이나 환경적 제약(Environmental Constraint)에서 수행된 실험 사이의 오해를 유발하는 비교를 방지하는 데 필수적이다.

통계적 평가(Statistical Evaluation)는 가장 높은 성능을 보인 실행 결과에만 의존하는 대신 여러 독립적인 난수 시드에서 획득한 결과를 집계해야 한다. 평균 반환값(Mean Return), 표준편차(Standard Deviation), 신뢰구간(Confidence Interval), 수렴 성공률(Convergence Success Rate)은 알고리즘의 성능(Performance)과 신뢰성(Reliability)에 대한 상호 보완적인 정보를 제공한다. 실패하거나 완료되지 않은 실험은 투명하게 보고되어야 하며, 학습 결과(Training Result)와 독립 평가 결과(Independent Evaluation Result)는 결과 테이블 내에서 명확하게 구분되어야 한다.

WG-RL-13 내에서 확립한 재현성 프레임워크(Reproducibility Framework)는 통제된 시드 설정(Controlled Seeding), 체계적인 디버깅(Systematic Debugging), 실험 대기열 관리(Experiment Queue Management), 표준화된 결과 테이블(Standardized Result Table)을 통합된 공학적 작업 흐름(Unified Engineering Workflow)으로 결합한다. 각각의 알고리즘과 환경 조합은 독립 실행형 소스 파일 규약(Standalone Source File Convention)과 의사코드 정합성(Pseudocode Alignment)을 유지해야 한다. 이러한 실무적 방법은 고전적 강화학습(Classical Reinforcement Learning)과 Volume 30에서 소개하는 고급 심층 강화학습 구현(Advanced Deep Reinforcement Learning Implementation)을 위한 일관된 실험 기반(Consistent Experimental Foundation)을 구축한다.

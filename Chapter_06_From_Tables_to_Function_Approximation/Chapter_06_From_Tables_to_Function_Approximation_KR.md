**Volume 10. Reinforcement Learning**

# 06. From Tables to Function Approximation

## 06.00 Why Tables Break Down

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

테이블 기반 강화학습(Tabular Reinforcement Learning)은 각 상태(State) 또는 상태-행동 쌍(State-Action Pair)의 추정 가치를 명시적으로 저장함으로써 순차적 의사결정(Sequential Decision-Making)을 수행하는 기본적인 접근 방식이다. 몬테카를로 방법(Monte Carlo Methods), SARSA 및 Q-학습(Q-Learning)과 같은 알고리즘은 이러한 테이블을 활용하여 축적된 지식을 표현한다. 이러한 표현 방식은 작고 이산적인 환경에서는 효과적이지만, 환경의 복잡성이 증가함에 따라 실질적인 한계가 더욱 두드러진다.

테이블 기반 표현(Tabular Representation)에서는 모든 상태를 독립적인 개체로 취급하며, 각각의 상태-행동 조합에 별도의 저장 공간이 필요하다. 상태 가치 테이블(State-Value Table)은 상태마다 하나의 항목을 포함하는 반면, 행동 가치 테이블(Action-Value Table)은 상태-행동 쌍마다 하나의 항목을 포함한다. 따라서 테이블 기반 강화학습의 메모리 요구량(Memory Requirements)은 상태의 수와 선택 가능한 행동의 수에 비례하여 증가한다.

차원의 저주(Curse of Dimensionality)는 테이블 기반 방법이 비실용적으로 변하는 가장 근본적인 원인 중 하나이다. 환경에 여러 상태 변수(State Variables)가 포함되면 전체 이산 상태(Discrete States)의 수는 각 변수의 해상도(Resolution)에 따라 곱셈적으로 증가한다. 예를 들어, 10개의 상태 변수를 포함하는 환경에서 각 변수를 10개의 이산 구간(Discrete Intervals)으로 분할하면 행동을 고려하기 전에도 100억 개의 가능한 상태가 생성된다.

상태 공간(State Space)이 이러한 규모에 도달하면 메모리 사용량(Memory Consumption)은 심각한 공학적 제약(Engineering Constraint)이 된다. 100억 개의 상태와 10개의 가능한 행동을 결합하면 결과적으로 Q-테이블(Q-Table)에는 1,000억 개의 항목이 필요하다. 32비트 부동소수점 값(32-bit Floating-Point Values)을 사용하면 보조 데이터 구조(Auxiliary Data Structures), 방문 횟수 카운터(Visitation Counters) 및 추가적인 연산 자원을 제외하더라도 테이블 자체에 약 400GB의 메모리가 필요하다.

강화학습(Reinforcement Learning)이 연속 상태 공간(Continuous State Space)에서 동작할 경우 이러한 문제는 더욱 복잡해진다. 위치(Position), 속도(Velocity), 가속도(Acceleration), 각도 방향(Angular Orientation), 모터 토크(Motor Torque)와 같은 물리적 변수(Physical Variables)는 이론적으로 동작 범위 내에서 무한히 많은 값을 가질 수 있다. 기존 테이블은 가능한 모든 구성에 독립적인 항목을 할당할 수 없으므로 직접적인 테이블 기반 표현은 수학적으로 비실용적이다.

상태 이산화(State Discretization)는 연속 변수를 유한한 구간으로 분할하고 각 관측값(Observation)을 해당 이산 상태에 할당함으로써 초기 해결책을 제공한다. 그러나 이러한 방식은 표현 정확도(Representation Accuracy)와 계산 복잡도(Computational Complexity) 사이에 근본적인 상충 관계(Trade-off)를 발생시킨다. 거친 이산화(Coarse Discretization)는 메모리 요구량을 줄이지만 중요한 정보를 손실하며, 세밀한 이산화(Fine Discretization)는 더 많은 세부 정보를 보존하지만 테이블의 크기를 급격하게 증가시킨다.

이산화는 서로 다른 행동이 필요한 물리적으로 상이한 상황들을 동일한 이산 상태에 할당하는 상태 앨리어싱(State Aliasing) 문제를 발생시킬 수도 있다. 예를 들어, 균형 유지 로봇(Balancing Robot)은 각속도(Angular Velocity)의 작은 변화에 따라 상당히 다른 제어 응답(Control Response)이 필요할 수 있다. 이러한 차이가 무시되면 에이전트(Agent)는 여러 상황에서 낮은 성능을 보이는 평균화된 행동(Averaged Behavior)을 학습할 수 있다.

테이블 기반 강화학습의 또 다른 주요 한계는 독립적으로 표현된 상태 사이에서 일반화(Generalization)가 이루어지지 않는다는 점이다. 하나의 상태-행동 쌍에 대한 추정 가치를 갱신하더라도 인접한 상태-행동 쌍의 추정값은 직접적으로 개선되지 않는다. 두 상태가 거의 동일한 물리적 특성을 가지고 있더라도 기존 테이블은 정보를 공유하기 위한 추가적인 메커니즘(Mechanism) 없이는 이러한 유사성을 자동으로 활용할 수 없다.

이러한 일반화 능력의 부재는 샘플 효율성(Sample Efficiency)을 크게 저하시킨다. 에이전트는 신뢰할 수 있는 가치 추정값(Value Estimates)을 확보하기 위해 관련된 상태-행동 조합을 반복적으로 경험해야 한다. 상태 공간이 확장됨에 따라 충분한 탐색 범위(Coverage)를 확보하는 데 필요한 상호작용(Interaction)의 횟수도 충족하기 어려워진다. 광범위한 학습을 수행한 이후에도 잠재적으로 중요한 많은 상태가 탐색되지 않은 채 남아 있을 수 있다.

대규모 환경에서는 경험(Experience)이 상태 공간 전체에 균일하게 분포하는 경우가 드물기 때문에 희소 방문(Sparse Visitation) 문제로 인해 학습이 더욱 복잡해진다. 자주 발생하는 상태는 수많은 갱신을 받는 반면, 드물게 발생하거나 도달하기 어려운 상태는 불확실한 추정값을 유지한다. 이러한 불균형(Imbalance)은 신뢰성이 낮은 정책(Policy)을 생성할 수 있으며, 특히 드물게 발생하는 상황이 중요한 운영 의사결정이나 안전 관련 사건과 연관될 경우 더욱 심각한 문제가 된다.

환경의 복잡성이 증가함에 따라 고전적인 수렴 보장(Convergence Guarantees)의 실질적인 의미도 감소한다. 테이블 기반 Q-학습(Tabular Q-Learning)은 충분한 탐색(Exploration)과 적절한 학습률(Learning Rate)을 포함한 특정 가정이 충족되면 최적 행동 가치(Optimal Action Values)로 수렴할 수 있다. 그러나 수십억 개의 상태-행동 조합에 대해 이러한 조건을 충족하려면 이론적으로 수렴이 가능하더라도 현실적으로 감당하기 어려운 수준의 상호작용이 필요할 수 있다.

테이블의 한계는 FrozenLake와 MountainCar 및 CartPole과 같은 환경을 비교함으로써 확인할 수 있다. FrozenLake는 본질적으로 이산적인 상태 표현(Discrete State Representation)을 제공하므로 테이블을 쉽게 구성할 수 있다. 반면 MountainCar와 CartPole은 위치, 속도 및 각운동(Angular Motion)을 포함하는 연속 관측값(Continuous Observations)을 제공하므로 기존 테이블 기반 알고리즘을 적용하기 전에 추가적인 표현 메커니즘(Representation Mechanism)이 필요하다.

산업용 로봇공학(Industrial Robotics)은 다차원 센서 관측값(Multidimensional Sensor Observations), 액추에이터 구성(Actuator Configurations), 환경 조건(Environmental Conditions) 및 동적 상호작용(Dynamic Interactions)을 통해 훨씬 더 높은 복잡성을 발생시킨다. 자율이동로봇(Autonomous Mobile Robot, AMR)은 위치 추정(Localization), 장애물 거리(Obstacle Distance), 바퀴 속도(Wheel Velocity), 배터리 상태(Battery Conditions) 및 주행 목표(Navigation Objectives)를 동시에 고려할 수 있다. 가능한 모든 조합을 열거하면 실질적인 테이블 저장 및 탐색 능력을 훨씬 초과하는 상태 공간이 생성된다.

함수 근사(Function Approximation)는 독립적인 테이블 항목을 매개변수화된 수학적 함수(Parameterized Mathematical Function)로 대체함으로써 이러한 한계를 해결한다. 에이전트는 가능한 모든 가치를 명시적으로 저장하는 대신 서로 다른 상태의 가치를 추정할 수 있는 공유 매개변수(Shared Parameters)의 집합을 학습한다. 이러한 표현 방식은 개별 경험에서 획득한 지식이 관련된 특성을 가진 다른 상태의 예측(Prediction)에도 영향을 미칠 수 있도록 한다.

선형 함수 근사(Linear Function Approximation)는 고전적인 테이블 기반 강화학습에서 확장 가능한 가치 추정(Scalable Value Estimation)으로 전환하기 위한 접근하기 쉬운 방법을 제공한다. 상태는 특징 벡터(Feature Vector)를 통해 표현되며, 추정 가치는 이러한 특징들의 가중 결합(Weighted Combination)을 통해 계산된다. 학습 과정에서는 독립적인 테이블 항목이 아닌 공유 가중치(Shared Weights)를 수정함으로써 상대적으로 낮은 계산 요구량을 유지하면서 제어된 일반화(Controlled Generalization)를 가능하게 한다.

타일 코딩(Tile Coding)과 같은 특징 구성(Feature Construction) 방법은 상태 공간 내에서 서로 중첩되는 영역을 활성화함으로써 이러한 표현 방식을 더욱 개선한다. 서로 인접한 관측값은 의미 있는 차이를 유지하면서 활성 특징(Active Features)을 공유할 수 있다. 이러한 접근 방식은 일반화(Generalization)와 국소적 정확도(Local Accuracy) 사이에서 실용적인 균형을 제공하며, 기존 테이블과 더욱 높은 표현력을 가진 비선형 함수 근사기(Nonlinear Function Approximator) 사이의 중간 표현 방식을 확립한다.

함수 근사는 공유 매개변수가 가치 추정값 사이에 의존성(Dependency)을 생성하기 때문에 새로운 문제도 발생시킨다. 하나의 예측을 개선하기 위한 갱신(Update)이 의도하지 않게 다른 예측의 성능을 저하시킬 수 있다. 함수 근사(Function Approximation), 부트스트래핑(Bootstrapping) 및 오프 정책 학습(Off-Policy Learning)의 결합은 치명적 삼요소(Deadly Triad)를 형성하며, 특정 학습 조건에서 불안정성(Instability) 또는 발산(Divergence)을 발생시킬 수 있다.

신경망 기반 가치 함수(Neural Value Function)는 관측값과 기대 반환값(Expected Return) 사이의 비선형 관계(Nonlinear Relationship)를 학습함으로써 이러한 원리를 확장한다. 신경망(Neural Network)은 수동으로 구성된 특징에 전적으로 의존하는 대신 복잡한 환경에 적합한 내부 표현(Internal Representation)을 개발할 수 있다. 그러나 더욱 높은 표현 능력(Representational Capacity)은 최적화(Optimization), 연산 자원(Computational Resources), 학습 안정성(Training Stability) 및 체계적인 성능 평가(Systematic Performance Evaluation)에 대한 추가적인 요구사항을 발생시킨다.

따라서 테이블에서 함수 근사로의 전환은 단순한 메모리 최적화(Memory Optimization)가 아니라 근본적인 아키텍처 변화(Architectural Change)를 의미한다. 이러한 전환은 공유 표현(Shared Representation), 일반화(Generalization) 및 매개변수화된 가치 추정(Parameterized Value Estimation)을 통해 고전적 강화학습(Classical Reinforcement Learning)과 확장 가능한 학습 시스템(Scalable Learning Systems)을 연결한다. 이러한 원리는 선형 함수 근사, 신경망 기반 가치 함수 및 제30권(Volume 30)에서 다루는 심층 강화학습(Deep Reinforcement Learning) 방법의 기반을 확립한다.

## 06.01 Linear Function Approximation [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

선형 함수 근사(Linear Function Approximation)는 테이블 기반 강화학습(Tabular Reinforcement Learning)에서 매개변수화된 가치 추정(Parameterized Value Estimation)으로 전환하기 위한 실용적인 방법을 제공한다. 에이전트(Agent)는 모든 상태 또는 상태-행동 쌍에 대해 독립적인 가치를 유지하는 대신 수치적 특징(Numerical Features)의 가중 결합(Weighted Combination)을 통해 가치 함수(Value Function)를 표현한다. 이러한 접근 방식은 저장 공간 요구량을 줄이고 개별 경험에서 획득한 지식이 관련된 상태의 예측에 영향을 미칠 수 있도록 한다.

선형 함수 근사의 기본 원리는 관련된 수치 정보를 포함하는 특징 벡터(Feature Vector)를 통해 각각의 상태를 표현하는 것이다. 각 특징은 추정 가치(Estimated Value)에 대한 기여도를 결정하는 조정 가능한 가중치(Adjustable Weight)와 연결된다. 가치 함수는 특징 벡터와 가중치 벡터(Weight Vector)의 내적(Inner Product)을 통해 계산되며, 이를 통해 기대 미래 반환값(Expected Future Return)에 대한 간결한 수학적 표현을 확립한다.

상태 가치 추정(State-Value Estimation)에서 근사 가치 함수(Approximate Value Function)는 V(s; w) = wᵀφ(s)로 표현된다. 여기서 s는 현재 상태(Current State), φ(s)는 해당 상태의 특징 벡터, w는 조정 가능한 가중치 벡터를 나타낸다. 행동 가치 추정(Action-Value Estimation)의 경우 해당 표현식은 Q(s, a; w) = wᵀφ(s, a)이며, 이를 통해 환경 상태(Environmental State)와 선택된 행동(Selected Action)에 대한 정보를 모두 표현에 포함할 수 있다.

선형(Linear)이라는 용어는 원래 관측값(Observation)과 출력(Output) 사이의 관계가 아니라 조정 가능한 매개변수(Adjustable Parameters)와 추정 가치 사이의 관계를 구체적으로 의미한다. 특징에는 다항식 항(Polynomial Terms), 삼각 함수(Trigonometric Functions), 방사 기저 함수(Radial Basis Functions)를 포함하는 환경 변수의 비선형 변환(Nonlinear Transformation)이 포함될 수 있다. 따라서 선형 함수 근사는 적절한 특징 구성(Feature Construction)을 통해 비선형 가치 관계(Nonlinear Value Relationships)를 표현할 수 있다.

기존 가치 테이블(Value Table)은 원-핫 특징 인코딩(One-Hot Feature Encoding)을 사용하는 선형 함수 근사의 특수한 사례로 해석할 수 있다. 각 상태는 자신의 독립적인 테이블 항목에 해당하는 정확히 하나의 특징을 활성화한다. 이러한 표현은 테이블 기반 동작(Tabular Behavior)을 재현하지만 일반화(Generalization)를 제공하지는 않는다. 더욱 간결한 특징 표현(Feature Representation)은 여러 상태가 매개변수를 공유할 수 있도록 하여 중복성(Redundancy)을 줄이고 확장성(Scalability)을 향상시킨다.

특징 선택(Feature Selection)은 근사 정확도(Approximation Accuracy)와 학습 성능(Learning Performance)을 결정하는 데 핵심적인 역할을 수행한다. 관련 특징은 기대 반환값과 최적 의사결정(Optimal Decision)에 영향을 미치는 환경 특성을 포착해야 한다. 로봇 제어(Robotic Control)에서는 이러한 특성에 위치(Position), 속도(Velocity), 방향(Orientation), 가속도(Acceleration) 및 목표까지의 거리(Distance from a Target)가 포함될 수 있다. 관련성이 낮거나 불충분한 특징은 학습 효과를 감소시키고 체계적인 예측 오차(Systematic Prediction Error)를 발생시킬 수 있다.

특징 정규화(Feature Normalization)는 환경 변수들이 서로 다른 수치 범위(Numerical Range) 또는 물리적 단위(Physical Unit)를 가질 때 특히 중요하다. 특징 크기의 큰 차이는 불균형한 매개변수 갱신(Parameter Update)을 발생시키고 최적화 안정성(Optimization Stability)에 부정적인 영향을 미칠 수 있다. 특징을 비교 가능한 범위로 조정하는 스케일링(Scaling)은 균형 잡힌 기울기 기여도(Gradient Contribution)를 유지하고, 수치적 조건(Numerical Conditioning)을 개선하며, 적절한 학습률(Learning Rate)의 선택을 용이하게 한다.

선형 함수 근사를 활용한 학습은 예측 가치(Predicted Value)와 학습 목표값(Learning Target) 사이의 차이를 줄이기 위해 가중치 벡터를 조정하는 과정을 포함한다. 몬테카를로 예측(Monte Carlo Prediction)에서는 관측된 누적 할인 반환값(Cumulative Discounted Return)이 목표값(Target Value)을 제공한다. 이러한 반환값과 현재 추정값 사이의 차이는 예측 오차(Prediction Error)를 정의하며, 확률적 경사 하강법(Stochastic Gradient Descent)을 통해 매개변수를 갱신하는 데 사용된다.

시간차 학습(Temporal Difference Learning)은 즉각적인 보상(Immediate Reward)과 추정된 미래 가치(Estimated Future Value)를 활용하여 학습 목표값을 구성함으로써 이러한 접근 방식을 확장한다. 1단계 시간차 예측(One-Step TD Prediction)에서 시간차 오차(Temporal Difference Error)는 δ = r + γV(s\'; w) − V(s; w)로 표현된다. 여기서 r은 관측된 보상, γ는 할인 계수(Discount Factor), s\'는 다음 상태(Subsequent State)를 나타낸다. 이러한 공식은 에피소드(Episode)가 종료될 때까지 기다리지 않고 점진적 학습(Incremental Learning)을 수행할 수 있도록 한다.

이에 대응하는 준경사 시간차 갱신(Semi-Gradient TD Update)은 w ← w + αδφ(s)로 표현되며, 여기서 α는 학습률을 나타낸다. 이러한 갱신은 시간차 오차와 현재 상태의 활성 특징(Active Features)에 따라 공유 매개변수(Shared Parameters)를 수정한다. 부트스트래핑된 목표값(Bootstrapped Target)이 현재 매개변수 벡터에 의존하더라도 미분(Differentiation) 과정에서는 고정된 값으로 취급하기 때문에 이를 준경사 방법(Semi-Gradient Method)이라고 한다.

행동 가치 근사(Action-Value Approximation)의 경우 동일한 학습 원리를 SARSA와 Q-학습(Q-Learning)에 통합할 수 있다. SARSA는 현재 행동 정책(Behavior Policy)에 의해 선택된 행동을 사용하여 목표값을 구성하는 반면, Q-학습은 다음 상태의 최대 추정 행동 가치(Maximum Estimated Action Value)를 사용한다. 두 알고리즘 모두 직접적인 Q-테이블 갱신(Q-Table Update)을 여러 상태-행동 조합의 예측에 영향을 미치는 매개변수 조정(Parameter Adjustment)으로 대체한다.

행동이 이산적(Discrete)인 경우 실용적인 구현 방법은 선택 가능한 각 행동에 독립적인 가중치 벡터를 할당하는 것이다. 동일한 상태 특징(State Features)을 서로 다른 행동별 가중치(Action-Specific Weights)와 결합하여 각각의 기대 반환값을 추정한다. 이러한 구조는 상태 사이의 일반화 능력을 유지하면서 행동 선택(Action Selection)과 매개변수 갱신을 단순화한다. 또는 통합 상태-행동 특징 표현(Unified State-Action Feature Representation)을 활용하여 행동 사이의 관계를 포착할 수도 있다.

일반화는 서로 다른 상태가 동일하거나 중첩되는 특징(Overlapping Features)을 활성화할 수 있기 때문에 발생한다. 따라서 특정 특징과 연결된 가중치를 갱신하면 여러 상태의 추정 가치가 동시에 변화한다. 이러한 메커니즘(Mechanism)은 특징 표현이 의미 있는 환경적 유사성(Environmental Similarity)을 포착할 때 샘플 효율성(Sample Efficiency)을 향상시킨다. 그러나 부적절한 매개변수 공유(Parameter Sharing)는 상당히 다른 의사결정이 필요한 상태 사이에 간섭(Interference)을 발생시킬 수 있다.

선형 함수 근사는 유한한 특징 집합(Finite Feature Set)이 실제 가치 함수(True Value Function)를 충분히 표현하지 못할 수 있기 때문에 표현 편향(Representation Bias)을 발생시키기도 한다. 특징의 수를 증가시키면 근사 능력(Approximation Capacity)을 향상시킬 수 있지만, 계산 비용(Computational Cost)과 학습 데이터에 대한 민감도(Sensitivity)도 증가할 수 있다. 따라서 효과적인 표현 설계(Representation Design)는 모델 복잡도(Model Complexity), 예측 정확도(Prediction Accuracy), 일반화 능력(Generalization Capability) 및 가용 연산 자원(Available Computational Resources) 사이의 균형을 필요로 한다.

MountainCar는 관측값이 연속적인 위치 및 속도 변수로 구성되기 때문에 선형 함수 근사를 평가하기 위한 유용한 벤치마크(Benchmark)를 제공한다. 에이전트는 제한된 엔진 출력(Engine Power)에도 불구하고 목표 지점에 도달하기 위해 충분한 운동량(Momentum)을 축적하는 방법을 학습해야 한다. 원시 선형 특징(Raw Linear Features)은 필요한 가치 관계를 표현하기에 불충분할 수 있으므로 비선형 기저 함수(Nonlinear Basis Functions)와 더욱 높은 표현력을 가진 특징 표현의 활용이 요구된다.

CartPole은 카트 위치(Cart Position), 카트 속도(Cart Velocity), 막대 각도(Pole Angle) 및 막대 각속도(Pole Angular Velocity)에 대한 연속 관측값을 제공하는 또 다른 중요한 벤치마크이다. 선형 행동 가치 근사기(Linear Action-Value Approximator)는 다차원 Q-테이블(Multidimensional Q-Table)을 구성하지 않고 이러한 변수들을 처리할 수 있다. 적절한 특징 스케일링(Feature Scaling)과 특징 상호작용(Feature Interaction)은 상대적으로 낮은 계산 요구량을 유지하면서 균형 유지 행동(Balancing Behavior)의 표현을 개선할 수 있다.

함수 근사를 강화학습에 통합할 때는 수렴 특성(Convergence Properties)을 신중하게 고려해야 한다. 온 정책 선형 시간차 예측(On-Policy Linear TD Prediction)은 적절한 학습률과 상태 방문 조건(State Visitation Conditions)을 포함한 특정 가정이 충족될 경우 수렴할 수 있다. 그러나 이러한 수렴 보장(Convergence Guarantees)이 모든 제어 알고리즘(Control Algorithm)에 자동으로 적용되는 것은 아니며, 특히 함수 근사가 부트스트래핑(Bootstrapping) 및 오프 정책 학습(Off-Policy Learning)과 결합될 때는 더욱 그렇다.

WG-RL-02 구현 과정(Implementation Track)에서 모델 D17은 MountainCar와 CartPole에 선형 함수 근사를 적용한다. 비교 실험(Comparative Experiments)을 통해 이산화된 테이블 기반 방법(Discretized Tabular Methods)과 누적 보상(Cumulative Reward), 학습 안정성(Learning Stability), 샘플 효율성(Sample Efficiency), 매개변수 수(Parameter Count) 및 계산 비용(Computational Cost)을 비교할 수 있다. 이러한 기반은 타일 코딩(Tile Coding), 신경망 기반 가치 함수(Neural Value Function) 및 제30권(Volume 30)에서 소개하는 심층 강화학습 아키텍처(Deep Reinforcement Learning Architecture)로의 전환을 준비한다.

## 06.02 Tile Coding and Feature Construction

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

상태 이산화(State Discretization)는 연속 관측값(Continuous Observations)을 포함하는 환경에 고전적인 테이블 기반 강화학습 알고리즘(Tabular Reinforcement Learning Algorithm)을 적용하기 위한 실용적인 메커니즘(Mechanism)을 제공한다. 가능한 모든 수치적 상태를 독립적으로 표현하는 대신 이산화는 연속 변수를 유한한 구간의 집합으로 분할한다. 이후 관측된 각 상태는 기존 Q-테이블(Q-Table)에 접근하고 갱신하는 데 사용할 수 있는 이산 식별자(Discrete Identifier)로 매핑된다.

상태 이산화의 주요 목적은 의사결정(Decision-Making)에 필수적인 정보를 손실하지 않으면서 사실상 무한한 관측 공간(Observation Space)을 관리 가능한 유한 표현(Finite Representation)으로 변환하는 것이다. 이러한 변환은 Q-학습(Q-Learning)과 같은 기존 알고리즘이 매개변수화된 가치 함수(Parameterized Value Function) 없이도 동작할 수 있도록 한다. 그러나 결과적으로 생성되는 정책(Policy)의 효과는 이산화된 표현(Discretized Representation)의 품질과 해상도(Resolution)에 크게 의존한다.

연속 상태(Continuous State)는 일반적으로 여러 환경 변수를 포함하는 벡터(Vector)로 표현된다. 각 변수에는 사전에 정의된 수치 범위(Numerical Range)가 할당되며, 일반적으로 빈(Bin)이라고 불리는 지정된 개수의 구간으로 분할된다. 관측값(Observation)이 수신되면 각각의 구성 요소가 해당하는 빈으로 매핑되며, 이를 통해 원래 연속 공간(Continuous Space)의 특정 영역을 나타내는 다차원 이산 상태(Multidimensional Discrete State)가 생성된다.

균일 이산화(Uniform Discretization)는 선택된 동작 범위 전체에서 각 변수를 동일한 너비의 구간으로 분할한다. 이러한 접근 방식은 계산 비용(Computational Cost)이 낮고 구현이 간단하며 초기 실험 기준선(Experimental Baseline)을 설정하는 데 적합하다. 그러나 균일 이산화는 모든 영역에서 유사한 수준의 표현 정밀도(Representational Precision)가 필요하다고 가정하기 때문에 환경 동역학(Environmental Dynamics)이 상태 공간 전체에서 크게 달라지는 경우에는 적합하지 않을 수 있다.

비균일 이산화(Nonuniform Discretization)는 관측 공간의 서로 다른 영역에 상이한 해상도를 할당함으로써 이러한 한계를 해결한다. 중요한 상태 전이(Critical Transition)가 발생하거나 정밀한 제어(Precise Control)가 필요한 영역은 더 작은 구간으로 분할할 수 있으며, 상대적으로 민감도가 낮은 영역은 더 큰 구간을 사용할 수 있다. 이러한 구성은 표현 효율성(Representational Efficiency)을 향상시키지만 환경 동역학에 대한 추가적인 지식이나 수집된 경험에 대한 실증적 분석(Empirical Analysis)을 필요로 한다.

관측 변수가 이론적으로 무한한 범위(Unbounded Range)를 가질 때는 적절한 수치적 경계(Numerical Boundary)를 선택하는 것이 특히 중요하다. 실용적인 구현에서는 물리적 동작 제약(Physical Operating Constraints), 환경 사양(Environment Specifications) 또는 예비 탐색(Preliminary Exploration) 과정에서 수집된 통계적 관측값(Statistical Observations)을 활용하여 경계를 설정할 수 있다. 선택된 경계를 벗어나는 값은 가장 가까운 유효 구간으로 제한(Clipping)할 수 있지만, 과도한 제한은 중요한 상태 차이를 은폐할 수 있다.

개별 변수가 이산화되면 각각의 빈 인덱스(Bin Index)를 결합하여 고유한 상태 식별자(State Identifier)를 구성한다. 다차원 인덱스(Multidimensional Index)는 혼합 기수 인덱싱(Mixed-Radix Indexing)을 통해 단일 정수(Single Integer)로 변환될 수 있으며, 이를 통해 기존의 2차원 Q-테이블(Two-Dimensional Q-Table)에 효율적으로 접근할 수 있다. 또는 개별 상태 변수와 선택 가능한 이산 행동(Discrete Actions)에 대응하는 별도의 축을 구성하여 테이블의 다차원 구조(Multidimensional Structure)를 유지할 수도 있다.

전체 이산 상태의 수는 각각의 상태 변수(State Variable)에 할당된 빈의 개수를 곱하여 결정된다. 예를 들어, 4개의 연속 변수(Continuous Variables)를 포함하는 환경에서 변수마다 10개의 빈을 할당하면 10,000개의 이산 상태가 생성된다. 2개의 이산 행동을 선택할 수 있다면 해당 Q-테이블은 20,000개의 항목을 포함한다. 각 변수의 빈 개수를 20개로 증가시키면 테이블의 크기는 320,000개의 항목으로 확장된다.

이산화된 상태 표현을 구성한 이후에는 기존 Q-학습 알고리즘의 갱신 메커니즘(Update Mechanism)을 근본적으로 변경하지 않고 적용할 수 있다. 행동 가치 갱신(Action-Value Update)은 Q(s, a) ← Q(s, a) + α[r + γ max Q(s\', a\') − Q(s, a)]로 표현되며, 최댓값 연산(Maximization)은 다음 상태에서 선택 가능한 행동 전체를 대상으로 수행된다. 현재 상태(Current State)와 다음 상태(Subsequent State)는 모두 동일한 이산화 절차(Discretization Procedure)를 통해 획득된다.

행동 선택(Action Selection)은 일반적으로 탐색(Exploration)과 활용(Exploitation) 사이의 균형을 유지하는 입실론-탐욕 정책(Epsilon-Greedy Policy)을 사용하여 수행된다. 탐색 과정에서 에이전트(Agent)는 선택 가능한 행동을 무작위로 선택하는 반면, 활용 과정에서는 가장 높은 추정 Q-값(Estimated Q-Value)을 가진 행동을 선택한다. 탐색 확률(Exploration Probability)을 점진적으로 감소시키면 잠재적으로 더 나은 행동을 발견할 수 있는 충분한 기회를 유지하면서 축적된 지식을 점차 더 많이 활용할 수 있다.

서로 다른 연속 관측값이 동일한 테이블 항목에 할당될 수 있기 때문에 학습 과정은 이산화 해상도(Discretization Resolution)에 민감하게 반응한다. 상태 앨리어싱(State Aliasing)이라고 알려진 이러한 현상은 서로 상충하는 경험(Conflicting Experiences)이 동일한 행동 가치를 갱신하도록 만들 수 있다. 하나의 빈에 포함된 관측값들이 서로 다른 제어 응답(Control Response)을 요구하는 경우 학습된 정책(Learned Policy)은 일관성을 잃거나 신뢰성 있는 동작에 필요한 정밀도를 달성하지 못할 수 있다.

MountainCar는 위치(Position)와 속도(Velocity)로 구성된 2차원 연속 관측 공간(Two-Dimensional Continuous Observation Space)을 통해 이산화된 Q-학습(Discretized Q-Learning)의 실용적인 적용 사례를 보여준다. 두 변수는 모두 유한한 구간으로 분할될 수 있으며, 선택 가능한 이산 행동에 대해 관리 가능한 Q-테이블을 생성한다. 에이전트는 반복적인 상호작용(Interaction)을 통해 운동량(Momentum)을 축적하는 방법을 학습하지만, 성능은 이산화가 관련된 움직임 패턴(Movement Patterns)을 얼마나 효과적으로 포착하는지에 따라 달라진다.

CartPole은 카트 위치(Cart Position), 카트 속도(Cart Velocity), 막대 각도(Pole Angle) 및 막대 각속도(Pole Angular Velocity)라는 4개의 연속 관측 변수를 통해 더욱 높은 표현 복잡도(Representational Complexity)를 도입한다. 각 변수가 균형 유지 행동(Balancing Behavior)에 미치는 영향이 서로 다르기 때문에 각각 상이한 이산화 해상도가 필요할 수 있다. 지나치게 거친 각도 구간(Angular Interval)은 정밀한 보정 행동(Corrective Action)을 방해할 수 있으며, 불필요하게 세밀한 구간은 메모리 요구량(Memory Requirements)을 증가시키고 방문 빈도(Visitation Frequency)를 감소시킨다.

Acrobot은 이산화된 강화학습에서 발생하는 차원 문제(Dimensionality Challenges)를 더욱 명확하게 보여준다. 표준 관측 표현(Standard Observation Representation)은 사인(Sine)과 코사인(Cosine) 값을 통해 관절 방향(Joint Orientation)을 나타내는 구성 요소와 각속도를 포함하여 총 6개의 수치적 구성 요소로 이루어진다. 각 구성 요소를 독립적으로 이산화하면 중복되거나 도달할 수 없는 조합이 다수 생성될 수 있으므로 표현 설계(Representation Design)와 효율적인 상태 인코딩(State Encoding)이 특히 중요하다.

MountainCarContinuous와 Pendulum은 연속 관측값뿐만 아니라 연속 행동 공간(Continuous Action Space)도 도입한다. 기존 테이블 기반 Q-학습은 유한 행동 집합(Finite Action Set)을 필요로 하므로 이러한 환경에 알고리즘을 적용하기 위해서는 행동 이산화(Action Discretization)도 수행해야 한다. 연속 제어 명령(Continuous Control Commands)은 사전에 정의된 행동 수준(Action Levels)으로 매핑되며, 이 과정에서 제어 정밀도(Control Precision), 탐색 복잡도(Exploration Complexity) 및 Q-테이블 크기 사이에 추가적인 상충 관계(Trade-off)가 발생한다.

Taxi는 표준 환경이 이미 유한한 이산 상태 공간(Finite Discrete State Space)을 포함하고 있기 때문에 상호 보완적인 벤치마크(Complementary Benchmark)를 제공한다. 연속 제어 환경(Continuous Control Environment)과 달리 테이블 기반 Q-학습을 적용하기 전에 수치적 상태 이산화(Numerical State Discretization)를 수행할 필요가 없다. 비교 실험(Comparative Experiments)에 Taxi를 포함하면 Q-학습 알고리즘 자체의 고유한 동작 특성과 연속 관측값의 이산화로 인해 발생하는 성능 한계(Performance Limitations)를 구분하는 데 도움이 된다.

WG-RL-02 구현 과정(Implementation Track)에서 모델 D14는 CartPole, Acrobot, MountainCar, MountainCarContinuous, Pendulum 및 Taxi 환경에 대한 이산화된 테이블 기반 Q-학습(Discretized Tabular Q-Learning)을 다룬다. 비교 평가(Comparative Evaluation)에서는 누적 보상(Cumulative Reward), 적용 가능한 경우의 성공률(Success Rate), 상태 방문 범위(State Visitation Coverage), 메모리 사용량(Memory Consumption) 및 학습 안정성(Training Stability)을 검토해야 한다. 이러한 실험은 강화학습 환경이 더욱 복잡해짐에 따라 중첩 특징 표현(Overlapping Feature Representation), 타일 코딩(Tile Coding) 및 함수 근사(Function Approximation)가 필요한 이유를 이해하기 위한 실용적인 기준선(Baseline)을 확립한다.

## 06.03 Convergence Issues The Deadly Triad

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

수렴(Convergence)은 에이전트(Agent)가 반복적인 상호작용(Interaction)을 통해 신뢰할 수 있는 가치 추정값(Value Estimates)과 안정적인 의사결정 행동(Decision-Making Behavior)을 개발해야 한다는 점에서 강화학습(Reinforcement Learning)의 근본적인 요구사항이다. 고전적인 테이블 기반 알고리즘(Tabular Algorithm)은 적절한 가정하에서 잘 확립된 수렴 특성(Convergence Properties)을 가지지만, 함수 근사(Function Approximation)의 도입은 학습의 수학적 구조를 변화시키고 추가적인 불안정성(Instability)의 원인을 발생시킨다.

치명적 삼요소(Deadly Triad)는 함수 근사(Function Approximation), 부트스트래핑(Bootstrapping), 오프 정책 학습(Off-Policy Learning)이라는 세 가지 근본적인 강화학습 메커니즘(Mechanism) 사이의 상호작용을 의미한다. 각각의 메커니즘은 독립적으로 상당한 실용적 이점을 제공하지만, 이들이 동시에 결합되면 불안정한 학습 동역학(Learning Dynamics)이나 무한한 발산(Unbounded Divergence)이 발생할 수 있다. 이러한 상호작용을 이해하는 것은 신뢰할 수 있는 가치 기반 강화학습 시스템(Value-Based Reinforcement Learning System)을 개발하는 데 필수적이다.

함수 근사는 독립적으로 저장된 가치 추정값을 매개변수화된 수학적 표현(Parameterized Mathematical Representation)으로 대체한다. 선형 근사기(Linear Approximator), 타일 코딩(Tile Coding) 및 신경망(Neural Network)은 여러 상태가 공통 매개변수(Common Parameters)를 공유할 수 있도록 하여 일반화(Generalization)를 개선하고 메모리 요구량(Memory Requirements)을 감소시킨다. 그러나 하나의 예측을 개선하기 위해 공유 매개변수(Shared Parameters)를 수정하면 의도하지 않게 다른 예측도 변화할 수 있으며, 상태 공간(State Space) 전체의 학습 갱신 사이에 의존성(Dependency)이 발생한다.

부트스트래핑은 관측된 전체 반환값(Complete Return)에만 의존하는 대신 다른 추정값을 활용하여 추정 가치를 갱신하는 과정을 의미한다. 시간차 학습(Temporal Difference Learning)은 점진적 갱신(Incremental Update)을 지원하고 학습 효율성(Learning Efficiency)을 향상시키기 위해 부트스트래핑을 사용한다. 그러나 부정확한 추정값은 연속적인 학습 목표값(Learning Target)을 통해 전파될 수 있으며, 기존 오차를 점진적으로 수정하는 대신 오히려 증폭시킬 가능성이 있다.

오프 정책 학습은 에이전트가 서로 다른 행동 정책(Behavior Policy)에 의해 생성된 경험을 활용하여 목표 정책(Target Policy)을 평가하거나 개선할 수 있도록 한다. Q-학습(Q-Learning)은 행동 정책에 의해 선택된 행동과 관계없이 다음 상태의 최대 추정 행동 가치(Maximum Estimated Action Value)를 학습 목표값으로 사용하기 때문에 대표적인 사례이다. 이러한 분리는 유연한 탐색(Exploration)과 경험 재사용(Experience Reuse)을 지원하지만 학습 분포(Learning Distribution)와 방문 분포(Visitation Distribution) 사이에 차이를 발생시킨다.

이러한 세 가지 메커니즘의 상호작용은 부정확한 예측이 학습 목표값에 영향을 미치고, 공유 매개변수가 상태 전체에 예측 오차(Prediction Error)를 분산시키며, 오프 정책 샘플링(Off-Policy Sampling)이 어떤 오차에 대해 수정 갱신(Corrective Update)을 수행할지 결정하는 피드백 과정(Feedback Process)을 형성한다. 불리한 조건에서는 이러한 과정이 근사 오차(Approximation Error)를 반복적으로 증폭시켜 가치 추정값과 매개변수 크기(Parameter Magnitude)가 의미 있는 해로 수렴하지 않고 지속적으로 증가하도록 만들 수 있다.

고전적인 테이블 기반 Q-학습(Tabular Q-Learning)은 각각의 상태-행동 쌍(State-Action Pair)이 독립적인 저장 공간을 가지기 때문에 이러한 문제 중 상당 부분을 회피할 수 있다. 하나의 테이블 항목을 갱신하더라도 관련되지 않은 다른 항목이 직접적으로 수정되지는 않는다. 유한한 상태-행동 공간(Finite State-Action Space), 유계 보상(Bounded Rewards), 충분한 탐색(Sufficient Exploration), 할인(Discounting) 및 적절한 학습률(Learning Rate)에 관한 표준 가정이 충족되면 테이블 기반 Q-학습은 최적 행동 가치 함수(Optimal Action-Value Function)로 수렴할 수 있다.

선형 함수 근사(Linear Function Approximation)는 동일한 가중치 벡터(Weight Vector)가 다수의 상태 가치(State Value) 또는 행동 가치(Action Value) 추정값에 영향을 미칠 수 있기 때문에 근본적으로 다른 갱신 구조(Update Structure)를 도입한다. 근사기가 수학적으로 단순하고 계산 효율성(Computational Efficiency)이 높더라도 매개변수 공유(Parameter Sharing)는 서로 상충하는 학습 방향(Learning Direction)을 발생시킬 수 있다. 따라서 독립적인 테이블 기반 표현에 대해 확립된 안정성 보장(Stability Guarantees)을 선형 근사에 자동으로 적용할 수는 없다.

선형 함수 근사를 활용한 온 정책 시간차 예측(On-Policy Temporal Difference Prediction)은 안정적인 학습을 이해하기 위한 중요한 기준을 제공한다. 특징 표현(Feature Representation), 상태 방문(State Visitation) 및 학습률에 관한 적절한 가정이 충족되면 선형 시간차 예측(Linear TD Prediction)은 투영된 벨만 고정점(Projected Bellman Fixed Point)으로 수렴할 수 있다. 이러한 결과는 부트스트래핑과 함수 근사가 반드시 발산을 발생시키지 않고도 공존할 수 있음을 보여준다.

투영된 벨만 고정점은 선택된 함수 근사기의 표현 능력(Expressive Capacity)에 의해 제약되는 해(Solution)를 나타낸다. 실제 가치 함수(True Value Function)가 표현 가능한 특징 공간(Representable Feature Space)의 외부에 존재할 수 있기 때문에 학습 알고리즘은 정확한 해(Exact Solution)보다는 표현 가능한 적절한 근사해(Approximate Solution)를 탐색한다. 이러한 투영(Projection)은 샘플링된 상태의 분포에 의존하므로 표현(Representation)과 경험(Experience) 사이의 관계가 특히 중요해진다.

할인된 정책 평가(Discounted Policy Evaluation)를 위한 벨만 연산자(Bellman Operator)는 최대 노름(Maximum Norm)에서 수축 특성(Contraction Property)을 가지며, 이는 반복적인 연산을 통해 가치 함수 사이의 차이가 감소한다는 것을 의미한다. 그러나 함수 근사를 도입하고 갱신된 가치를 제한된 표현 공간(Restricted Representation Space)으로 투영하면 이러한 동작 특성이 변화할 수 있다. 오프 정책 샘플링에서는 투영과 벨만 연산의 결합이 수렴에 필요한 수축 특성을 유지하지 못할 수 있다.

베어드의 반례(Baird\'s Counterexample)는 선형 함수 근사를 활용한 오프 정책 시간차 학습(Off-Policy Temporal Difference Learning)에서 발생하는 발산을 보여주는 고전적인 사례이다. 이 사례는 작은 마르코프 의사결정 과정(Markov Decision Process, MDP)과 정교하게 구성된 특징 표현을 사용하여 단순한 환경 동역학(Environmental Dynamics)에서도 매개변수 추정값(Parameter Estimates)이 제한 없이 증가할 수 있음을 보여준다. 이는 불안정성이 심층 신경망(Deep Neural Network)이나 복잡한 환경에만 국한되지 않는다는 사실을 확립한다.

중요도 샘플링(Importance Sampling)은 샘플링된 경험에 상대적인 행동 확률(Action Probability)에 따른 가중치를 부여함으로써 행동 정책과 목표 정책 사이의 특정 분포 차이(Distribution Difference)를 보정하는 메커니즘을 제공한다. 그러나 큰 중요도 가중치(Importance Weight)는 특히 두 정책이 크게 다른 경우 상당한 분산(Variance)을 발생시킬 수 있다. 또한 중요도 샘플링만으로는 일반적으로 오프 정책 학습, 부트스트래핑 및 함수 근사의 결합으로 발생하는 불안정성을 해결할 수 없다.

경사 시간차 방법(Gradient Temporal Difference Methods)은 명시적인 최적화 목적함수(Optimization Objective)와 연관된 갱신 방식을 개발함으로써 이러한 문제를 해결한다. GTD2 및 TDC와 같은 알고리즘은 보조 매개변수 추정값(Auxiliary Parameter Estimates)을 활용하여 평균 제곱 투영 벨만 오차(Mean Squared Projected Bellman Error)를 최소화하고자 한다. 적절한 이론적 가정하에서 이러한 방법은 기존 준경사 시간차 방법(Semi-Gradient TD Methods)이 발산할 수 있는 특정 오프 정책 선형 예측(Off-Policy Linear Prediction) 문제에 대해 수렴 보장을 제공한다.

실용적인 안정화 기법(Stabilization Techniques)에는 보수적인 학습률(Conservative Learning Rate), 특징 정규화(Feature Normalization), 제한된 매개변수 갱신(Bounded Parameter Update) 및 탐색 분포(Exploration Distribution)의 신중한 관리도 포함된다. 이러한 방법은 수치적 불안정성(Numerical Instability)과 과도한 매개변수 증가를 감소시킬 수 있지만, 보편적인 수렴 보장(Universal Convergence Guarantee)으로 해석되어서는 안 된다. 학습 알고리즘은 유한한 실험 과정에서 겉보기에는 안정적인 동작을 보이더라도 이론적으로는 여전히 발산에 취약할 수 있다.

신경망 기반 가치 강화학습(Neural Value-Based Reinforcement Learning)에서는 비선형 함수 근사기(Nonlinear Function Approximator)가 추가적인 최적화 복잡도(Optimization Complexity)를 도입하기 때문에 치명적 삼요소가 특히 중요해진다. 경험 재생(Experience Replay)은 연속적인 학습 샘플 사이의 상관관계(Correlation)를 감소시킬 수 있으며, 목표 신경망(Target Network)은 부트스트래핑된 학습 목표값을 일시적으로 안정화할 수 있다. 이러한 메커니즘은 실질적인 학습 동작을 개선하지만 오프 정책 신경망 기반 가치 추정과 관련된 모든 수렴 문제를 제거하지는 못한다.

실험적 평가(Experimental Evaluation)는 실제 수렴(Genuine Convergence)과 일시적인 성능 향상(Temporary Performance Improvement)을 구분해야 한다. 누적 보상(Cumulative Reward)만을 모니터링하면 불안정한 가치 추정값이나 지속적으로 증가하는 매개변수 크기가 은폐될 수 있다. 추가적인 평가 지표에는 시간차 오차(Temporal Difference Error), 예측 가치 분포(Predicted Value Distribution), 기울기 노름(Gradient Norm), 매개변수 노름(Parameter Norm) 및 독립적인 난수 시드(Random Seed)에 따른 성능이 포함된다. 학습 정책(Training Policy)과 평가 정책(Evaluation Policy)을 비교하는 것도 분포 차이와 관련된 불안정성을 식별하는 데 도움이 된다.

WG-RL-02 학습 과정(Learning Progression)에서 수렴 분석(Convergence Analysis)은 이산화된 테이블 기반 Q-학습(Discretized Tabular Q-Learning), 선형 함수 근사 및 초기 신경망 기반 가치 함수(Neural Value Function)를 연결한다. MountainCar, CartPole 및 소규모 이산 환경을 활용한 통제 실험(Controlled Experiments)은 표현 방식과 갱신 메커니즘이 안정성에 어떠한 영향을 미치는지 보여줄 수 있다. 치명적 삼요소에 대한 이해는 심층 강화학습(Deep Reinforcement Learning)을 다루는 제30권(Volume 30)에서 개발되는 안정화 전략(Stabilization Strategies)과 고급 가치 기반 알고리즘(Advanced Value-Based Algorithms)의 이론적 기반을 확립한다.

## 06.04 First Neural Value Functions SARSA Network and Q Network [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

신경망 기반 가치 함수(Neural Value Function)는 수동으로 구성된 가치 표현(Value Representation)을 학습 가능한 신경망(Trainable Neural Network)으로 대체함으로써 고전적인 강화학습(Classical Reinforcement Learning)에서 심층 강화학습(Deep Reinforcement Learning)으로 전환하는 중요한 단계를 나타낸다. 테이블에 독립적인 가치를 저장하거나 사전에 정의된 특징에만 의존하는 대신 신경망은 환경 관측값(Environmental Observation)으로부터 기대 미래 반환값(Expected Future Return)을 직접 추정하는 매개변수화된 표현(Parameterized Representation)을 학습한다.

신경망을 도입하는 근본적인 동기는 환경 상태(Environmental State)와 기대 반환값(Expected Return) 사이의 복잡한 비선형 관계(Nonlinear Relationship)를 근사할 수 있는 능력에 있다. 선형 함수 근사(Linear Function Approximation)는 수동으로 구성된 특징의 품질에 크게 의존하는 반면, 신경망은 학습을 통해 내부 표현(Internal Representation)을 점진적으로 개발할 수 있다. 이러한 능력은 관측 공간(Observation Space)의 차원과 복잡도가 증가함에 따라 더욱 중요해진다.

신경망 기반 행동 가치 함수(Neural Action-Value Function)는 일반적으로 Q(s, a; θ)로 표현되며, 여기서 s는 현재 상태(Current State), a는 선택된 행동(Selected Action), θ는 학습 가능한 신경망 매개변수(Trainable Network Parameters)를 나타낸다. 이산 행동(Discrete Action)을 사용하는 환경에서는 단일 신경망이 상태 관측값(State Observation)을 입력으로 받아 선택 가능한 모든 행동의 추정 행동 가치(Estimated Action Value)를 동시에 출력할 수 있으며, 이를 통해 행동 선택(Action Selection)과 가치 추정(Value Estimation)을 단순화한다.

기본적인 신경망 기반 가치 네트워크(Neural Value Network)는 일반적으로 입력층(Input Layer), 하나 이상의 완전 연결 은닉층(Fully Connected Hidden Layer), 비선형 활성화 함수(Nonlinear Activation Function) 및 출력층(Output Layer)으로 구성된다. 입력 차원(Input Dimension)은 선택된 상태 표현(State Representation)에 대응하며, 출력 차원(Output Dimension)은 선택 가능한 이산 행동의 개수에 대응한다. 은닉층은 환경 관측값을 행동에 따른 기대 반환값(Action-Dependent Expected Return)의 추정을 지원하는 내부 특징(Internal Features)으로 변환한다.

분류 신경망(Classification Network)과 달리 신경망 기반 행동 가치 네트워크(Neural Action-Value Network)는 일반적으로 제한되지 않은 선형 출력층(Unrestricted Linear Output Layer)을 사용한다. 이는 예측된 Q-값(Q-Value)이 양수 또는 음수일 수 있으며 확률(Probability)을 나타낼 필요가 없기 때문이다. 출력에 소프트맥스 활성화 함수(Softmax Activation Function)를 적용하면 추정 가치가 불필요하게 제한된다. 대신 신경망은 현재 정책(Policy)에 따른 행동 선택을 유도할 수 있도록 상대적인 크기를 가지는 수치적 예측값(Numerical Prediction)을 학습한다.

SARSA 네트워크(SARSA Network)는 기존 Q-테이블(Q-Table)을 신경망 기반 행동 가치 근사기(Neural Action-Value Approximator)로 대체함으로써 고전적인 온 정책 시간차 제어(On-Policy Temporal Difference Control)를 확장한다. 에이전트(Agent)는 현재 상태를 관측하고 행동 정책(Behavior Policy)에 따라 행동을 선택하며, 환경으로부터 보상(Reward)을 수신한 후 동일한 정책을 사용하여 다음 행동(Subsequent Action)을 선택한다. 이러한 경험(Experience)은 점진적인 신경망 갱신(Incremental Neural Network Update)을 구성하는 데 필요한 정보를 제공한다.

1단계 SARSA 학습 목표값(One-Step SARSA Learning Target)은 y = r + γQ(s\', a\'; θ)로 표현된다. 여기서 r은 즉각적인 보상(Immediate Reward), γ는 할인 계수(Discount Factor), a\'는 현재 행동 정책에 의해 선택된 다음 행동(Next Action)을 나타낸다. 이러한 목표값과 예측 가치 Q(s, a; θ) 사이의 차이는 시간차 오차(Temporal Difference Error)를 정의하며, 경사 기반 최적화(Gradient-Based Optimization)를 통해 신경망 매개변수를 조정하는 데 사용된다.

Q-네트워크(Q-Network)는 유사한 신경망 아키텍처(Neural Network Architecture)를 사용하지만 서로 다른 학습 목표값을 적용함으로써 고전적인 오프 정책 Q-학습(Off-Policy Q-Learning)을 확장한다. 행동 정책에 의해 실제로 선택된 다음 행동을 평가하는 대신 알고리즘은 다음 상태(Next State)에서 선택 가능한 최대 추정 행동 가치(Maximum Estimated Action Value)를 사용한다. 이러한 차이는 신경망이 탐색 행동(Exploratory Behavior)을 통해 경험을 수집하면서 탐욕적 목표 정책(Greedy Target Policy)을 근사할 수 있도록 한다.

1단계 Q-네트워크 목표값(One-Step Q-Network Target)은 y = r + γ max Q(s\', a\'; θ)로 표현되며, 최댓값 연산(Maximization)은 다음 상태에서 선택 가능한 모든 행동을 대상으로 수행된다. 신경망 매개변수는 예측된 행동 가치와 부트스트래핑된 목표값(Bootstrapped Target) 사이의 차이를 감소시키도록 조정된다. SARSA 네트워크와 달리 Q-네트워크는 학습 경험(Training Experience)을 생성하는 정책과 서로 다를 수 있는 목표 정책(Target Policy)을 기반으로 학습한다.

두 신경망 기반 가치 알고리즘은 모두 제곱 시간차 오차(Squared Temporal Difference Error)를 학습 손실(Training Loss)로 사용할 수 있으며, 이는 L(θ) = ½[y − Q(s, a; θ)]²로 표현된다. 기존 준경사 갱신(Semi-Gradient Update) 과정에서 학습 목표값은 신경망을 통해 미분되지 않고 상수(Constant)로 취급된다. 역전파(Backpropagation)는 선택된 행동 가치 예측에 대한 기울기(Gradient)를 계산하며, 최적화 알고리즘(Optimizer)은 예측 오차(Prediction Error)를 감소시키기 위해 신경망 매개변수를 수정한다.

종료 상태(Terminal State)의 처리는 올바른 학습 목표값을 구성하는 데 필수적이다. 환경의 상태 전이(State Transition)가 실제 종료 상태(Genuine Terminal State)에 도달하면 이후의 할인된 가치(Discounted Value)는 포함되지 않아야 하며, 목표값은 즉각적인 보상이 된다. 시간 제한에 의한 중단(Time-Limit Truncation)은 실제 종료(Genuine Termination)와 구분되어야 한다. 인위적으로 중단된 에피소드(Episode)는 기본적인 작업 정의(Task Definition)에 따라 여전히 의미 있는 미래 가치(Future Value)를 가질 수 있기 때문이다.

신경망이 테이블 기반 가치 표현(Tabular Value Representation)을 대체하더라도 탐색(Exploration)은 여전히 필요하다. 입실론-탐욕 정책(Epsilon-Greedy Policy)은 에이전트가 무작위로 선택된 행동과 가장 높은 예측 가치(Predicted Value)에 해당하는 행동 사이를 전환할 수 있도록 한다. 탐색 일정(Exploration Schedule)은 신중하게 설계되어야 한다. 탐색을 지나치게 일찍 감소시키면 불충분한 상태 방문 범위(State Coverage), 편향된 학습 경험(Biased Training Experience) 및 부정확한 신경망 기반 가치 추정값(Neural Value Estimate)이 발생할 수 있기 때문이다.

FrozenLake는 테이블 기반 행동 가치 표현(Tabular Action-Value Representation)과 신경망 기반 행동 가치 표현(Neural Action-Value Representation)을 비교하기 위한 유용한 초기 환경을 제공한다. 이산 상태 식별자(Discrete State Identifier)는 원-핫 인코딩 벡터(One-Hot Encoded Vector)로 변환되어 소규모 신경망(Compact Neural Network)에 입력될 수 있다. 환경이 상대적으로 적은 수의 상태와 행동을 포함하기 때문에 실험 결과를 통해 독립적으로 갱신되는 Q-테이블 항목과 비교하여 공유 신경망 매개변수(Shared Neural Network Parameters)가 학습 동작(Learning Behavior)에 어떠한 영향을 미치는지 확인할 수 있다.

MountainCar는 연속 관측 공간(Continuous Observation Space)에서 신경망 기반 가치 근사(Neural Value Approximation)의 장점과 기술적 과제를 보여준다. 신경망은 위치(Position)와 속도(Velocity) 측정값을 입력받아 명시적인 상태 이산화(State Discretization) 없이 선택 가능한 이산 행동의 가치를 예측한다. 반복적인 환경 상호작용(Environmental Interaction)을 통해 신경망은 운동량 축적(Momentum Accumulation)과 목표 지점을 향한 성공적인 이동(Successful Navigation)에 관련된 비선형 가치 관계(Nonlinear Value Relationship)를 학습하고자 한다.

CartPole은 카트 위치(Cart Position), 카트 속도(Cart Velocity), 막대 각도(Pole Angle) 및 막대 각속도(Pole Angular Velocity)를 포함하는 더욱 높은 차원의 제어 문제(Higher-Dimensional Control Problem)를 도입한다. 신경망 기반 행동 가치 네트워크는 이러한 연속 관측값(Continuous Observation)을 직접 처리하고 보정 행동(Corrective Action)과 관련된 기대 반환값을 추정할 수 있다. 관측값 정규화(Observation Normalization), 적절한 신경망 용량(Network Capacity) 및 신중하게 선택된 학습률(Learning Rate)은 학습 안정성(Training Stability)과 균형 유지 성능(Balancing Performance)에 상당한 영향을 미칠 수 있다.

신경망 기반 SARSA와 Q-네트워크는 앞서 소개한 치명적 삼요소(Deadly Triad)와 관련하여 평가되어야 한다. 신경망 기반 함수 근사(Neural Function Approximation)와 부트스트래핑(Bootstrapping)은 두 알고리즘 모두에 존재하지만, Q-네트워크는 추가적으로 오프 정책 학습(Off-Policy Learning)을 포함한다. 따라서 Q-네트워크의 학습 동역학(Learning Dynamics)은 특히 불안정해질 수 있다. 온 정책 신경망 기반 SARSA(On-Policy Neural SARSA)는 이러한 특정한 세 가지 요소의 결합을 회피하지만, 비선형 근사(Nonlinear Approximation)로 인해 여전히 보편적인 수렴 보장(Universal Convergence Guarantee)을 제공할 수는 없다.

WG-RL-02 구현 과정(Implementation Track)에서 모델 E01과 E02는 FrozenLake, MountainCar 및 CartPole을 통해 신경망 기반 SARSA와 Q-네트워크를 소개한다. 비교 실험(Comparative Experiment)에서는 누적 보상(Cumulative Reward), 성공률(Success Rate), 시간차 손실(Temporal Difference Loss), 매개변수 안정성(Parameter Stability), 샘플 효율성(Sample Efficiency) 및 계산 비용(Computational Cost)을 검토해야 한다. 이러한 초기 구현(Introductory Implementation)은 제30권(Volume 30)에서 개발되는 경험 재생(Experience Replay), 목표 신경망(Target Network), 심층 Q-네트워크(Deep Q-Network, DQN) 및 고급 심층 강화학습 알고리즘(Advanced Deep Reinforcement Learning Algorithm)의 개념적 기반(Conceptual Foundation)을 확립한다.

## 06.05 Bridge to Deep Reinforcement Learning Volume 30

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

고전적인 강화학습(Classical Reinforcement Learning)에서 심층 강화학습(Deep Reinforcement Learning)으로의 전환은 자율 에이전트(Autonomous Agent)가 복잡한 의사결정 문제(Decision-Making Problem)를 해결할 수 있는 능력의 근본적인 확장을 의미한다. 고전적인 방법은 상호작용(Interaction)을 통한 학습의 수학적 원리(Mathematical Principle)를 확립하는 반면, 심층 강화학습은 이러한 원리를 고차원 관측값(High-Dimensional Observation)을 처리하고 높은 표현력을 가진 내부 표현(Internal Representation)을 구성할 수 있는 신경망(Neural Network)과 통합한다.

테이블 기반 강화학습(Tabular Reinforcement Learning)은 상태 가치(State Value), 행동 가치(Action Value), 정책(Policy) 및 시간차 갱신(Temporal Difference Update)을 이해하기 위한 명확한 기반을 제공한다. 그러나 독립적으로 저장된 상태-행동 항목(State-Action Entry)에 대한 의존성은 연속 변수(Continuous Variable) 또는 광범위한 관측 공간(Observation Space)을 포함하는 환경에 대한 적용 가능성을 제한한다. 함수 근사(Function Approximation)는 관련된 경험 사이의 일반화(Generalization)를 지원하는 공유 매개변수(Shared Parameters)를 도입함으로써 이러한 한계를 해결한다.

선형 함수 근사(Linear Function Approximation)는 매개변수화된 강화학습(Parameterized Reinforcement Learning)으로 전환하기 위한 최초의 체계적인 단계를 확립한다. 에이전트(Agent)는 수치적 특징(Numerical Feature)의 가중 결합(Weighted Combination)을 통해 가능한 모든 상태를 명시적으로 열거하지 않고도 가치를 추정할 수 있다. 선형 근사기(Linear Approximator)는 계산 효율성(Computational Efficiency)과 중요한 이론적 통찰력을 제공하지만, 표현 능력(Representational Capability)은 여전히 적절한 특징의 선택(Feature Selection)과 구성(Feature Construction)에 크게 의존한다.

타일 코딩(Tile Coding)은 연속 관측 공간(Continuous Observation Space)에 중첩된 분할 영역(Overlapping Partition)을 구성함으로써 특징 기반 학습(Feature-Based Learning)을 확장한다. 여러 활성 특징(Active Feature)은 개별 경험이 인접 영역(Neighboring Region)에 영향을 미치면서 상태 사이의 국소적인 차이(Local Distinction)를 유지할 수 있도록 한다. 이러한 접근 방식은 구조화된 표현(Structured Representation)이 일반화와 샘플 효율성(Sample Efficiency)을 어떻게 향상시킬 수 있는지 보여주며, 고전적인 근사 방법(Classical Approximation Method)과 학습된 신경망 표현(Learned Neural Representation) 사이의 중요한 개념적 연결을 확립한다.

신경망 기반 가치 함수(Neural Value Function)는 학습 과정에서 표현 자체가 발전할 수 있도록 함으로써 이러한 원리를 확장한다. 신경망은 수동으로 설계된 특징에 전적으로 의존하는 대신 관측값을 기대 반환값(Expected Return)의 추정에 적합한 내부 표현으로 점진적으로 변환한다. 이러한 전환은 더욱 높은 근사 능력(Approximation Capacity)을 제공하지만, 최적화 복잡도(Optimization Complexity), 계산 요구량(Computational Requirements) 및 학습 구성(Training Configuration)에 대한 민감도(Sensitivity)도 증가시킨다.

초기 SARSA 네트워크(SARSA Network)와 Q-네트워크(Q-Network)는 고전적인 시간차 알고리즘(Temporal Difference Algorithm)이 학습 목적(Learning Objective)을 근본적으로 변경하지 않고도 신경망 기반 함수 근사기(Neural Function Approximator)와 함께 동작할 수 있음을 보여준다. 온 정책 학습(On-Policy Learning)과 오프 정책 학습(Off-Policy Learning) 사이의 구분은 여전히 핵심적인 요소이며, 직접적인 테이블 갱신(Table Update)은 경사 기반 매개변수 최적화(Gradient-Based Parameter Optimization)로 대체된다. 이러한 구현은 더욱 발전된 신경망 기반 강화학습 아키텍처(Neural Reinforcement Learning Architecture)의 직접적인 기반을 확립한다.

치명적 삼요소(Deadly Triad)는 심층 강화학습으로 전환하는 과정에서 여전히 핵심적인 이론적 문제로 남아 있다. 함수 근사, 부트스트래핑(Bootstrapping) 및 오프 정책 학습을 결합하면 예측 오차(Prediction Error)를 증폭시키는 불안정한 피드백 과정(Feedback Process)이 발생할 수 있다. 이러한 수렴 한계(Convergence Limitation)를 이해하는 것은 기존 Q-테이블(Q-Table)을 점점 더 복잡한 신경망으로 단순히 대체하는 대신 전문적인 안정화 메커니즘(Stabilization Mechanism)을 도입하는 이론적 동기를 제공한다.

심층 Q-네트워크(Deep Q-Network, DQN)는 경험 재생(Experience Replay)과 목표 신경망(Target Network)을 통합함으로써 초기 Q-네트워크를 확장한다. 경험 재생은 이전 환경 상태 전이(Environmental Transition)를 저장하고 학습 과정에서 이를 샘플링하여 시간적 상관관계(Temporal Correlation)를 감소시키고 경험 재사용(Experience Reuse)을 개선한다. 목표 신경망은 상대적으로 안정적인 부트스트래핑 학습 목표값(Bootstrapped Learning Target)을 제공함으로써 변화하는 예측값과 신경망 최적화(Network Optimization)를 감독하는 데 사용되는 가치 사이의 즉각적인 피드백을 감소시킨다.

고급 가치 기반 방법(Advanced Value-Based Method)은 기존 신경망 기반 Q-학습(Neural Q-Learning)과 관련된 한계를 추가적으로 해결한다. 이중 DQN(Double DQN)은 과대 추정 편향(Overestimation Bias)을 감소시키기 위해 행동 선택(Action Selection)과 행동 평가(Action Evaluation)를 분리하는 반면, 듀얼링 DQN(Dueling DQN)은 상태 가치 추정(State-Value Estimation)과 행동에 따른 이점(Advantage)을 분리한다. 우선순위 경험 재생(Prioritized Experience Replay)은 유용한 정보를 포함하는 상태 전이의 활용도를 향상시키며, 전문화된 아키텍처(Architecture)와 샘플링 전략(Sampling Strategy)이 학습 성능(Learning Performance)을 어떻게 개선할 수 있는지 보여준다.

정책 경사 방법(Policy Gradient Method)은 추정된 행동 가치로부터 행동을 도출하는 방식에만 의존하지 않고 매개변수화된 정책(Parameterized Policy)을 직접 최적화함으로써 대안적인 학습 패러다임(Learning Paradigm)을 도입한다. 이러한 방법은 연속 행동 공간(Continuous Action Space) 또는 복잡한 확률적 의사결정(Stochastic Decision-Making) 요구사항을 포함하는 환경에서 특히 중요하다. 액터-크리틱 아키텍처(Actor-Critic Architecture)는 정책 최적화(Policy Optimization)와 가치 추정(Value Estimation)을 결합하여 두 학습 접근 방식의 장점을 통합한다.

연속 제어 알고리즘(Continuous Control Algorithm)은 유한한 행동 집합(Finite Action Set)을 가진 환경을 넘어 강화학습의 적용 범위를 확장한다. DDPG, TD3 및 SAC와 같은 방법은 에이전트가 신경망 기반 정책(Neural Policy)을 통해 연속 제어 명령(Continuous Control Command)을 생성할 수 있도록 한다. 이러한 능력은 로봇 조작(Robotic Manipulation), 자율주행(Autonomous Navigation), 차량 제어(Vehicle Control) 및 산업 자동화(Industrial Automation)에서 특히 중요하며, 이러한 분야에서는 가능한 모든 제어 명령을 이산화(Discretization)하는 과정에서 허용하기 어려운 정밀도 한계(Precision Limitation)가 발생할 수 있다.

모델 기반 심층 강화학습(Model-Based Deep Reinforcement Learning)은 학습 가능한 환경 모델(Trainable Environment Model)을 도입함으로써 학습(Learning)과 계획(Planning) 사이의 고전적인 관계를 확장한다. 신경망 기반 동역학 모델(Neural Dynamics Model)은 미래 상태(Future State), 보상(Reward) 또는 잠재 표현(Latent Representation)을 예측할 수 있으며, 이를 통해 에이전트는 물리적 행동(Physical Action)을 실행하기 전에 잠재적인 행동을 평가할 수 있다. 이러한 발전은 고전적인 모델 기반 강화학습(Model-Based Reinforcement Learning)을 현대적인 월드 모델(World Model) 및 예측 기반 의사결정 아키텍처(Predictive Decision-Making Architecture)와 연결한다.

더욱 발전된 학습 패러다임은 직접적인 환경 상호작용(Environmental Interaction)의 비용이 높거나, 불완전하거나, 여러 에이전트에 분산되어 있는 상황을 다룬다. 오프라인 강화학습(Offline Reinforcement Learning)은 이전에 수집된 데이터셋(Dataset)을 활용하는 반면, 모방 학습(Imitation Learning)은 원하는 행동에 대한 시범 데이터(Demonstration)를 통합한다. 다중 에이전트 강화학습(Multi-Agent Reinforcement Learning)은 협력적 조정(Coordination)과 경쟁(Competition)을 도입하며, 메모리 기반 아키텍처(Memory-Based Architecture)는 부분 관측 환경(Partially Observable Environment)을 다룬다.

FrozenLake와 CartPole에서 MountainCarContinuous, MuJoCo 환경, Breakout 및 다중 에이전트 벤치마크(Multi-Agent Benchmark)로 이어지는 실험적 발전 과정(Experimental Progression)은 강화학습 문제의 복잡도가 증가하는 과정을 반영한다. 고전적인 강화학습 구현과 심층 강화학습 구현에서 표준화된 환경(Standardized Environment)을 재사용하면 표현 능력(Representation Capacity), 샘플 효율성, 계산 요구량, 정책 품질(Policy Quality) 및 학습 안정성(Training Stability)에 대한 의미 있는 비교를 수행할 수 있다.

제10권(Volume 10)에서 확립된 엔지니어링 기반(Engineering Foundation)은 제30권(Volume 30)에서 고급 알고리즘(Advanced Algorithm)을 구현할 때도 여전히 필수적이다. 일관된 환경 인터페이스(Environment Interface), 재현 가능한 난수 시드(Reproducible Random Seed), 표준화된 학습 루프(Standardized Training Loop), 경험 관리(Experience Management) 및 신뢰할 수 있는 평가 절차(Evaluation Procedure)는 체계적인 실험(Systematic Experimentation)을 지원한다. PyTorch는 주요 구현 프레임워크(Primary Implementation Framework)로 사용되며, 일관된 의사코드(Pseudocode)와 소스 코드 구조(Source Code Structure)는 알고리즘 비교(Algorithmic Comparison)와 확장(Extension)을 용이하게 한다.

심층 강화학습으로의 전환은 알고리즘 성능(Algorithmic Performance)을 넘어 실용적인 배포 고려사항(Deployment Consideration)도 도입한다. 신경망 기반 정책은 추론 지연시간(Inference Latency), 메모리 사용량(Memory Consumption), 에너지 효율성(Energy Efficiency), 환경 불확실성(Environmental Uncertainty) 및 운영 안전성(Operational Safety)과 관련된 제약 조건(Constraint) 내에서 동작해야 한다. 이러한 요구사항은 학습된 의사결정이 로봇 메커니즘(Robotic Mechanism)과 물리적 환경(Physical Environment)과의 상호작용에 직접적인 영향을 미치는 물리적 인공지능(Physical AI) 시스템에서 특히 중요해진다.

제10권은 이러한 고급 기술 발전을 이해하는 데 필요한 수학적 기반(Mathematical Foundation), 알고리즘 기반(Algorithmic Foundation) 및 엔지니어링 기반을 확립한다. 제6장(Chapter 06)은 테이블 기반 표현(Tabular Representation), 선형 근사(Linear Approximation), 타일 코딩, 수렴 분석(Convergence Analysis) 및 초기 신경망 기반 가치 함수를 연결함으로써 개념적 가교(Conceptual Bridge)의 역할을 수행한다. 제30권은 이러한 기반을 확장하여 확장 가능한 심층 강화학습(Scalable Deep Reinforcement Learning), 고급 자율 의사결정(Advanced Autonomous Decision-Making) 및 실용적인 지능형 시스템 배포(Intelligent System Deployment)로 발전시킨다.

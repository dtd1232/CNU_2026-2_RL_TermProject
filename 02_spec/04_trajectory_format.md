# 04. 궤적 파일 형식

`07_rl/scripts/export_trajectory.py`가 만드는 파일의 형식이다. 언리얼 엔진의 데이터 테이블로 바로 불러오도록 정했다.

**확인 상태.** 파이썬 쪽에서 파일이 만들어지고 내용이 맞는 것까지 확인했다. 언리얼에서 실제로 불러와 보지는 않았다. 불러올 때 문제가 생기면 형식을 고친다.

## 1. 파일

교전 하나에 파일 두 개가 나온다. `--plot`을 주면 그림도 나온다.

| 파일 | 내용 |
|---|---|
| `<이름>.csv` | 궤적. 언리얼 데이터 테이블용 |
| `<이름>.json` | 교전 요약. 정책, 기동, 빗나감 거리, 명중 여부 등 |
| `<이름>.png` | 위에서 본 그림과 옆에서 본 그림 (선택) |

## 2. 좌표와 단위

| 항목 | CSV | 비고 |
|---|---|---|
| 위치 | cm | 언리얼 단위. 입력(LP, GIP)은 m로 준다 |
| 좌표축 | X 앞, Y 오른쪽, Z 위 | 언리얼 축 그대로. 입력 좌표를 변환 없이 쓴다 |
| 각도 | 도 | 언리얼 Rotator의 Yaw, Pitch |
| 가속도 | g | |
| 시각 | 초 | 표적이 LP를 출발한 순간이 0 |

Roll은 내보내지 않는다. 선회할 때 기체를 기울이려면 언리얼에서 `MissileAccelG`, `TargetAccelG`의 부호와 크기로 만든다.

## 3. CSV 열

첫 줄은 열 이름이고, 한 줄이 한 시점이다. 첫 열은 데이터 테이블의 행 이름이다.

| 열 | 형식 | 내용 |
|---|---|---|
| `Name` | 문자열 | 행 이름. 00000부터 순서대로 |
| `Time` | 실수 | 시각 [초] |
| `Phase` | 문자열 | `Approach`, `Engage`, `End` |
| `MissileActive` | 정수 | 0이면 발사 전(GIP에 대기), 1이면 비행 중 |
| `MissileX`, `MissileY`, `MissileZ` | 실수 | 요격탄 위치 [cm] |
| `MissileYaw`, `MissilePitch` | 실수 | 요격탄 진행 방향 [도] |
| `TargetX`, `TargetY`, `TargetZ` | 실수 | 표적 위치 [cm] |
| `TargetYaw`, `TargetPitch` | 실수 | 표적 진행 방향 [도] |
| `MissileAccelG` | 실수 | 요격탄 횡가속도 [g]. 부호는 선회 방향 |
| `TargetAccelG` | 실수 | 표적 횡가속도 [g] |
| `Range` | 실수 | 요격탄과 표적 사이 거리 [cm] |

## 4. 구간

| `Phase` | 내용 | 요격탄 |
|---|---|---|
| `Approach` | 표적이 LP에서 GIP를 향해 직선으로 접근 | GIP에 대기 (`MissileActive` = 0) |
| `Engage` | 요격탄 발사부터 최근접점 직전까지. 정책이 유도한다 | 비행 중 |
| `End` | 최근접점. 마지막 한 줄 | 비행 중 |

- LP와 GIP의 거리가 8~12 km면 `Approach` 구간이 없고 바로 `Engage`로 시작한다.
- 12 km보다 멀면 거리가 `--engage-range`(기본 10 km)가 될 때 요격탄이 발사된다.
- 8 km보다 가까우면 오류를 낸다. 정책이 학습한 범위(8~12 km) 밖이기 때문이다.
- 마지막 줄의 `Range`가 빗나감 거리다.

## 5. 시간 간격

- 0.05초 간격(20 Hz)이다. 언리얼에서 프레임 사이는 보간해야 한다.
- `Approach` 구간은 0부터 0.05초 간격이고, `Engage` 구간은 발사 시각부터 0.05초 간격이다. 두 구간의 경계와 마지막 줄에서는 간격이 0.05초보다 짧다. 재생할 때 행 번호가 아니라 `Time` 열을 기준으로 보간한다.
- 종말에는 접근 속도가 약 1200 m/s라서 한 간격에 60 m를 움직인다. 명중 순간을 정확히 보이려면 마지막 줄(`End`)의 위치를 쓴다.

## 6. 요약 파일 (JSON)

단위는 m와 초다.

| 항목 | 내용 |
|---|---|
| `policy`, `maneuver`, `seed` | 입력 |
| `lp_m`, `gip_m` | 입력 좌표 |
| `engagement_start_range_m` | 요격탄 발사 시점의 거리 |
| `approach_duration_s`, `engagement_duration_s` | 구간 길이 |
| `miss_distance_m`, `hit`, `hit_radius_m` | 빗나감 거리, 명중 여부, 명중 기준 |
| `missile_speed_mps`, `target_speed_mps` | 속력 |
| `missile_accel_limit_g`, `guidance_lag_s` | 교전 설정 |
| `sample_period_s`, `rows` | 시간 간격, 줄 수 |

## 7. 언리얼 쪽 구조체 예시

데이터 테이블로 불러오려면 열 이름과 같은 필드를 가진 행 구조체가 필요하다. C++ 예시다. 블루프린트 구조체로 만들어도 된다.

```cpp
USTRUCT(BlueprintType)
struct FTrajectoryRow : public FTableRowBase
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadOnly) float Time = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) FString Phase;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) int32 MissileActive = 0;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) double MissileX = 0.0;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) double MissileY = 0.0;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) double MissileZ = 0.0;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float MissileYaw = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float MissilePitch = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) double TargetX = 0.0;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) double TargetY = 0.0;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) double TargetZ = 0.0;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float TargetYaw = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float TargetPitch = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float MissileAccelG = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) float TargetAccelG = 0.f;
    UPROPERTY(EditAnywhere, BlueprintReadOnly) double Range = 0.0;
};
```

위치가 최대 수백만 cm라서 위치와 거리는 `double`로 두었다.

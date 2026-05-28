import pytest
from httpx import AsyncClient


VALID_INPUT = {
    "age": 45,
    "gender": 1,
    "bmi": 27.5,
    "waist_cm": 92,
    "family_history_diabetes": 1,
    "family_history_hypertension": 0,
    "physical_activity_days_per_week": 2,
    "diet_score": 5,
    "salt_intake": 4,
    "smoking": 0,
    "alcohol": 1,
    "resting_hr": 78,
    "sleep_hours": 6.0,
}


@pytest.fixture
async def token(async_client: AsyncClient):
    await async_client.post("/user/create", json={"username": "testuser", "password": "testpass123"})
    resp = await async_client.post("/token", data={"username": "testuser", "password": "testpass123"})
    return resp.json()["access_token"]


# ── 1. API Functional Tests ────────────────────────────────────────
class TestAPIHealth:
    async def test_health_endpoint(self, async_client: AsyncClient):
        resp = await async_client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "has_diabetes" in data["targets"]


class TestUserAuth:
    async def test_create_user_duplicate(self, async_client: AsyncClient):
        await async_client.post("/user/create", json={"username": "testuser", "password": "testpass123"})
        resp = await async_client.post("/user/create", json={"username": "testuser", "password": "another"})
        assert resp.status_code == 400
        assert "already exists" in resp.json()["detail"]

    async def test_login_wrong_password(self, async_client: AsyncClient):
        await async_client.post("/user/create", json={"username": "testuser", "password": "testpass123"})
        resp = await async_client.post("/token", data={"username": "testuser", "password": "wrong"})
        assert resp.status_code == 400

    async def test_predict_without_token(self, async_client: AsyncClient):
        resp = await async_client.post("/predict", json=VALID_INPUT)
        assert resp.status_code == 401

    async def test_user_me(self, async_client: AsyncClient):
        await async_client.post("/user/create", json={"username": "meuser", "password": "mepass"})
        resp = await async_client.post("/token", data={"username": "meuser", "password": "mepass"})
        token = resp.json()["access_token"]
        resp = await async_client.get("/user/me", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["username"] == "meuser"
        assert "id" in data


class TestPredictEndpoint:
    async def _predict(self, async_client, token, payload=None):
        if payload is None:
            payload = VALID_INPUT
        resp = await async_client.post(
            "/predict", json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        return resp.json()

    async def test_valid_prediction_both(self, async_client: AsyncClient, token: str):
        data = await self._predict(async_client, token)
        assert "results" in data
        assert len(data["results"]) == 2
        for r in data["results"]:
            assert "risk_score" in r
            assert "risk_category" in r
            assert "risk_factors" in r
            assert 0.0 <= r["risk_score"] <= 1.0
            assert r["risk_category"] in ("low", "moderate", "high", "very high")
            assert len(r["risk_factors"]) == 5

    async def test_valid_prediction_diabetes(self, async_client: AsyncClient, token: str):
        data = await self._predict(async_client, token)
        diab = [r for r in data["results"] if r["target"] == "has_diabetes"][0]
        assert diab["label"] == "Diabetes"

    async def test_valid_prediction_hypertension(self, async_client: AsyncClient, token: str):
        data = await self._predict(async_client, token)
        hyp = [r for r in data["results"] if r["target"] == "has_hypertension"][0]
        assert hyp["label"] == "Hypertension"

    async def test_single_target_diabetes(self, async_client: AsyncClient, token: str):
        resp = await async_client.post(
            "/predict?target=has_diabetes", json=VALID_INPUT,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["results"]) == 1
        assert data["results"][0]["target"] == "has_diabetes"

    async def test_single_target_hypertension(self, async_client: AsyncClient, token: str):
        resp = await async_client.post(
            "/predict?target=has_hypertension", json=VALID_INPUT,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["results"]) == 1
        assert data["results"][0]["target"] == "has_hypertension"

    async def test_invalid_target(self, async_client: AsyncClient, token: str):
        resp = await async_client.post(
            "/predict?target=invalid", json=VALID_INPUT,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 400

    async def test_low_risk_input(self, async_client: AsyncClient, token: str):
        low_risk = VALID_INPUT.copy()
        low_risk.update({
            "age": 32, "bmi": 20, "waist_cm": 70,
            "family_history_diabetes": 0,
            "physical_activity_days_per_week": 7,
            "diet_score": 9, "salt_intake": 1,
            "resting_hr": 60, "sleep_hours": 8,
        })
        data = await self._predict(async_client, token, low_risk)
        for r in data["results"]:
            assert r["risk_score"] < 0.3

    async def test_high_risk_input(self, async_client: AsyncClient, token: str):
        high_risk = VALID_INPUT.copy()
        high_risk.update({
            "age": 72, "bmi": 38, "waist_cm": 130,
            "family_history_diabetes": 1, "smoking": 1, "alcohol": 1,
            "physical_activity_days_per_week": 0,
            "diet_score": 2, "salt_intake": 5,
            "resting_hr": 95, "sleep_hours": 4.5,
        })
        data = await self._predict(async_client, token, high_risk)
        for r in data["results"]:
            assert r["risk_score"] > 0.5

    async def test_boundary_age_30(self, async_client: AsyncClient, token: str):
        inp = VALID_INPUT.copy()
        inp["age"] = 30
        resp = await async_client.post("/predict", json=inp, headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200

    async def test_boundary_age_80(self, async_client: AsyncClient, token: str):
        inp = VALID_INPUT.copy()
        inp["age"] = 80
        resp = await async_client.post("/predict", json=inp, headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200

    async def test_extreme_bmi_12(self, async_client: AsyncClient, token: str):
        inp = VALID_INPUT.copy()
        inp["bmi"] = 12
        resp = await async_client.post("/predict", json=inp, headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200

    async def test_extreme_bmi_50(self, async_client: AsyncClient, token: str):
        inp = VALID_INPUT.copy()
        inp["bmi"] = 50
        resp = await async_client.post("/predict", json=inp, headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200

    async def test_bmi_out_of_range_low(self, async_client: AsyncClient, token: str):
        inp = VALID_INPUT.copy()
        inp["bmi"] = 10
        resp = await async_client.post("/predict", json=inp, headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 422

    async def test_bmi_out_of_range_high(self, async_client: AsyncClient, token: str):
        inp = VALID_INPUT.copy()
        inp["bmi"] = 55
        resp = await async_client.post("/predict", json=inp, headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 422

    async def test_waist_out_of_range_low(self, async_client: AsyncClient, token: str):
        inp = VALID_INPUT.copy()
        inp["waist_cm"] = 30
        resp = await async_client.post("/predict", json=inp, headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 422

    async def test_missing_field(self, async_client: AsyncClient, token: str):
        inp = VALID_INPUT.copy()
        del inp["age"]
        resp = await async_client.post("/predict", json=inp, headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 422

    async def test_gender_0(self, async_client: AsyncClient, token: str):
        inp = VALID_INPUT.copy()
        inp["gender"] = 0
        resp = await async_client.post("/predict", json=inp, headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200

    @pytest.mark.parametrize("field", ["smoking", "alcohol"])
    async def test_binary_fields(self, async_client: AsyncClient, token: str, field):
        for val in [0, 1]:
            inp = VALID_INPUT.copy()
            inp[field] = val
            resp = await async_client.post(
                "/predict", json=inp,
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == 200, f"Failed for {field}={val}"


# ── 2. History Endpoint Tests ─────────────────────────────────────
class TestHistoryEndpoint:
    async def test_history_empty(self, async_client: AsyncClient, token: str):
        resp = await async_client.get(
            "/user/1/history",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        assert resp.json() == []

    async def test_history_after_prediction(self, async_client: AsyncClient, token: str):
        await async_client.post(
            "/predict", json=VALID_INPUT,
            headers={"Authorization": f"Bearer {token}"},
        )
        resp = await async_client.get(
            "/user/1/history",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["risk_score"] > 0
        assert "input_data" in data[0]

    async def test_history_other_user_denied(self, async_client: AsyncClient):
        await async_client.post("/user/create", json={"username": "user1", "password": "pass1"})
        resp1 = await async_client.post("/token", data={"username": "user1", "password": "pass1"})
        token1 = resp1.json()["access_token"]

        await async_client.post("/user/create", json={"username": "user2", "password": "pass2"})
        resp2 = await async_client.post("/token", data={"username": "user2", "password": "pass2"})
        token2 = resp2.json()["access_token"]

        await async_client.post(
            "/predict", json=VALID_INPUT,
            headers={"Authorization": f"Bearer {token1}"},
        )

        resp = await async_client.get(
            "/user/1/history",
            headers={"Authorization": f"Bearer {token2}"},
        )
        assert resp.status_code == 403


# ── 3. Health Data Endpoint Tests ─────────────────────────────────
class TestHealthData:
    async def test_post_health_data(self, async_client: AsyncClient, token: str):
        resp = await async_client.post(
            "/health-data",
            json={"avg_daily_steps": 8000, "avg_resting_hr": 72, "avg_active_minutes": 30},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    async def test_get_health_data(self, async_client: AsyncClient, token: str):
        await async_client.post(
            "/health-data",
            json={"avg_daily_steps": 8000, "avg_resting_hr": 72, "avg_active_minutes": 30},
            headers={"Authorization": f"Bearer {token}"},
        )
        resp = await async_client.get(
            "/health-data",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["avg_daily_steps"] == 8000

    async def test_health_data_invalid_steps(self, async_client: AsyncClient, token: str):
        resp = await async_client.post(
            "/health-data",
            json={"avg_daily_steps": -1, "avg_resting_hr": 72, "avg_active_minutes": 30},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 422

    async def test_health_data_invalid_hr(self, async_client: AsyncClient, token: str):
        resp = await async_client.post(
            "/health-data",
            json={"avg_daily_steps": 5000, "avg_resting_hr": 200, "avg_active_minutes": 30},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 422

    async def test_health_data_requires_auth(self, async_client: AsyncClient):
        resp = await async_client.post(
            "/health-data",
            json={"avg_daily_steps": 8000, "avg_resting_hr": 72, "avg_active_minutes": 30},
        )
        assert resp.status_code == 401


# ── 4. Model Fairness / Bias Tests ────────────────────────────────
class TestModelFairness:
    async def _predict_many(self, inputs, async_client: AsyncClient, token: str):
        results = []
        for inp in inputs:
            resp = await async_client.post("/predict", json=inp, headers={"Authorization": f"Bearer {token}"})
            data = resp.json()
            results.append(data["results"][0]["risk_score"])
        return results

    async def test_age_group_consistency(self, async_client: AsyncClient, token: str):
        young = [dict(VALID_INPUT, age=a) for a in [30, 35, 40]]
        middle = [dict(VALID_INPUT, age=a) for a in [45, 50, 55]]
        older = [dict(VALID_INPUT, age=a) for a in [60, 65, 70]]

        young_scores = await self._predict_many(young, async_client, token)
        middle_scores = await self._predict_many(middle, async_client, token)
        older_scores = await self._predict_many(older, async_client, token)

        assert sum(older_scores) / len(older_scores) >= sum(young_scores) / len(young_scores), \
            "Expected monotonic age-risk relationship"

    async def test_gender_bmi_relationship(self, async_client: AsyncClient, token: str):
        female = dict(VALID_INPUT, gender=0, bmi=25, waist_cm=80)
        male = dict(VALID_INPUT, gender=1, bmi=25, waist_cm=88)

        f_resp = await async_client.post("/predict", json=female, headers={"Authorization": f"Bearer {token}"})
        m_resp = await async_client.post("/predict", json=male, headers={"Authorization": f"Bearer {token}"})

        f_score = f_resp.json()["results"][0]["risk_score"]
        m_score = m_resp.json()["results"][0]["risk_score"]
        assert abs(f_score - m_score) < 0.3, \
            f"Unexpected large gender gap: F={f_score:.3f}, M={m_score:.3f}"

    async def test_physical_activity_protective(self, async_client: AsyncClient, token: str):
        active = dict(VALID_INPUT, physical_activity_days_per_week=7)
        sedentary = dict(VALID_INPUT, physical_activity_days_per_week=0)

        active_resp = await async_client.post("/predict", json=active, headers={"Authorization": f"Bearer {token}"})
        sed_resp = await async_client.post("/predict", json=sedentary, headers={"Authorization": f"Bearer {token}"})

        assert sed_resp.json()["results"][0]["risk_score"] >= active_resp.json()["results"][0]["risk_score"], \
            "Sedentary should have >= risk of active"

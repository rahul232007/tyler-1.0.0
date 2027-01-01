"""Integration tests for Authentication flow and User Isolation."""

import asyncio
from uuid import uuid4

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_full_auth_lifecycle(client: AsyncClient):
    email = f"user_{uuid4().hex[:8]}@jarvis.ai"
    password = "StrongPassword987!"

    # 1. Register
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "display_name": "New Explorer"},
    )
    assert reg_res.status_code == 201
    user_data = reg_res.json()
    assert user_data["email"] == email
    assert user_data["display_name"] == "New Explorer"

    # Duplicate registration should be 409
    dup_res = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert dup_res.status_code == 409

    # 2. Login
    login_res = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 3. Read current user (/me)
    me_res = await client.get("/api/v1/auth/me", headers=headers)
    assert me_res.status_code == 200
    assert me_res.json()["email"] == email

    # 4. Update user preferences (/me PATCH)
    patch_res = await client.patch(
        "/api/v1/auth/me",
        headers=headers,
        json={"display_name": "Updated Name", "preferences": {"language": "tamil"}},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["display_name"] == "Updated Name"
    assert patch_res.json()["preferences"]["language"] == "tamil"

    invalid_preferences = await client.patch(
        "/api/v1/auth/me",
        headers=headers,
        json={"preferences": {"language": "Klingon"}},
    )
    assert invalid_preferences.status_code == 422
    current_user = await client.get("/api/v1/auth/me", headers=headers)
    assert current_user.json()["preferences"]["language"] == "tamil"

    # 5. Logout
    logout_res = await client.post("/api/v1/auth/logout", headers=headers)
    assert logout_res.status_code == 200

    # 6. Accessing /me after logout should now fail with 401
    post_logout_res = await client.get("/api/v1/auth/me", headers=headers)
    assert post_logout_res.status_code == 401


@pytest.mark.asyncio
async def test_user_isolation_memories(
    client: AsyncClient, auth_headers: dict[str, str]
):
    # User 1 creates a memory
    mem_res = await client.post(
        "/api/v1/memories/",
        headers=auth_headers,
        json={
            "category": "preference",
            "memory_key": "favorite_food",
            "value": {"item": "Dosa"},
            "is_sensitive": False,
        },
    )
    assert mem_res.status_code == 201
    memory_id = mem_res.json()["id"]

    # Register User 2
    user2_email = f"user2_{uuid4().hex[:8]}@jarvis.ai"
    await client.post(
        "/api/v1/auth/register",
        json={
            "email": user2_email,
            "password": "Password123!",
            "display_name": "User Two",
        },
    )
    login2 = await client.post(
        "/api/v1/auth/login",
        json={"email": user2_email, "password": "Password123!"},
    )
    user2_headers = {"Authorization": f"Bearer {login2.json()['access_token']}"}

    # User 2 tries to access User 1's memory -> 404
    forbidden_res = await client.get(
        f"/api/v1/memories/{memory_id}", headers=user2_headers
    )
    assert forbidden_res.status_code == 404

    # User 2's memories list should not contain User 1's memory
    list_res = await client.get("/api/v1/memories/", headers=user2_headers)
    assert list_res.status_code == 200
    assert len(list_res.json()) == 0


@pytest.mark.asyncio
async def test_refresh_rotation_and_reuse_revokes_token_family(client: AsyncClient):
    email = f"rotate_{uuid4().hex[:8]}@jarvis.ai"
    password = "RotationPassword987!"
    registered = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert registered.status_code == 201

    login = await client.post(
        "/api/v1/auth/login", json={"email": email, "password": password}
    )
    assert login.status_code == 200
    first = login.json()

    rotated = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": first["refresh_token"]}
    )
    assert rotated.status_code == 200
    second = rotated.json()
    assert second["refresh_token"] != first["refresh_token"]
    assert (
        await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {second['access_token']}"},
        )
    ).status_code == 200

    reused = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": first["refresh_token"]}
    )
    assert reused.status_code == 401
    family_revoked = await client.post(
        "/api/v1/auth/refresh", json={"refresh_token": second["refresh_token"]}
    )
    assert family_revoked.status_code == 401


@pytest.mark.asyncio
async def test_concurrent_refresh_attempts_revoke_reused_family(
    concurrent_client: AsyncClient,
):
    email = f"parallel_{uuid4().hex[:8]}@jarvis.ai"
    password = "ConcurrentPassword987!"
    assert (
        await concurrent_client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": password},
        )
    ).status_code == 201
    login = await concurrent_client.post(
        "/api/v1/auth/login", json={"email": email, "password": password}
    )
    refresh_token = login.json()["refresh_token"]

    attempts = await asyncio.gather(
        *[
            concurrent_client.post(
                "/api/v1/auth/refresh", json={"refresh_token": refresh_token}
            )
            for _ in range(2)
        ]
    )
    assert sorted(response.status_code for response in attempts) == [200, 401]
    new_token = next(
        response.json()["refresh_token"]
        for response in attempts
        if response.status_code == 200
    )
    assert (
        await concurrent_client.post(
            "/api/v1/auth/refresh", json={"refresh_token": new_token}
        )
    ).status_code == 401


@pytest.mark.asyncio
async def test_parallel_authenticated_users_are_isolated(
    concurrent_client: AsyncClient,
):
    credentials: list[dict[str, str]] = []
    for index in range(2):
        email = f"parallel_user_{index}_{uuid4().hex[:8]}@jarvis.ai"
        password = "ParallelPassword987!"
        registered = await concurrent_client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": password},
        )
        assert registered.status_code == 201
        login = await concurrent_client.post(
            "/api/v1/auth/login", json={"email": email, "password": password}
        )
        credentials.append(
            {"email": email, "token": login.json()["access_token"]}
        )

    responses = await asyncio.gather(
        *[
            concurrent_client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {item['token']}"},
            )
            for item in credentials * 5
        ]
    )
    assert all(response.status_code == 200 for response in responses)
    for response, credential in zip(responses, credentials * 5, strict=True):
        assert response.json()["email"] == credential["email"]

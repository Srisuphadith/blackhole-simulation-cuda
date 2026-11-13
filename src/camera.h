// camera.h — FPS-style camera (position + yaw/pitch) moved with WASD
#pragma once
#include "physics.h"

struct Camera {
    V3 pos;
    float yaw;    // radians, 0 = looking toward -z
    float pitch;  // radians, + = looking up

    static Camera initial() {
        Camera c;
        c.pos = v3(0.0f, 2.2f, 20.0f);
        c.yaw = 0.0f;
        c.pitch = -atanf(2.2f / 20.0f);  // aim at the black hole
        return c;
    }

    V3 forward() const {
        return v3(sinf(yaw) * cosf(pitch), sinf(pitch), -cosf(yaw) * cosf(pitch));
    }
    V3 right() const { return v3(cosf(yaw), 0.0f, sinf(yaw)); }
    V3 up() const { return cross(right(), forward()); }

    // move in camera space: f = forward, s = strafe right, u = world up
    void move(float f, float s, float u) {
        pos = pos + forward() * f + right() * s + v3(0, u, 0) * 1.0f;
        float r = length(pos);
        const float r_min = 1.3f;  // never enter the horizon
        if (r < r_min) pos = pos * (r_min / r);
    }

    void rotate(float dyaw, float dpitch) {
        yaw += dyaw;
        pitch = clampf(pitch + dpitch, -1.55f, 1.55f);
    }

    void apply(RenderParams& p) const {
        p.cam_pos = pos;
        p.cam_fwd = forward();
        p.cam_right = right();
        p.cam_up = up();
        float r = length(pos);
        p.r_escape = fmaxf(60.0f, r * 1.5f);
    }
};

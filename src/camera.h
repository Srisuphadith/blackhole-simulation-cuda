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

    // camera at `pos` aimed at the black hole
    static Camera looking_at_origin(V3 pos) {
        Camera c;
        c.pos = pos;
        V3 f = normalize(-pos);
        c.pitch = clampf(asinf(f.y), -1.55f, 1.55f);
        c.yaw = atan2f(f.x, -f.z);
        return c;
    }

    // Fixed test/benchmark views ("representative inputs"). 0 is the default benchmark view.
    static const int kNumViews = 5;
    static const char* view_name(int i) {
        static const char* names[kNumViews] = {"default", "close-up", "edge-on", "top-down", "far"};
        return names[i];
    }
    static Camera view(int i) {
        switch (i) {
            case 1: return looking_at_origin(v3(0.0f, 1.0f, 7.0f));    // strong lensing fills the frame
            case 2: return looking_at_origin(v3(0.0f, 0.3f, 15.0f));   // almost in the disk plane
            case 3: return looking_at_origin(v3(0.0f, 18.0f, 0.3f));   // looking down the spin axis
            case 4: return looking_at_origin(v3(25.0f, 6.0f, 40.0f));  // small black hole, mostly sky
            default: return initial();
        }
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

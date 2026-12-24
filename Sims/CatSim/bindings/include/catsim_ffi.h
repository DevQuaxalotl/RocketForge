/* C interface to catSim for RocketForge's catSim engine. Implemented in ../src/lib.rs; keep the two in step. */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CATSIM_NUM_PADS 34

/* The car presets RocketSim ships, for CatSimCarSpec.preset. */
enum {
	CATSIM_PRESET_OCTANE = 0,
	CATSIM_PRESET_DOMINUS = 1,
	CATSIM_PRESET_PLANK = 2,
	CATSIM_PRESET_BREAKOUT = 3,
	CATSIM_PRESET_HYBRID = 4,
	CATSIM_PRESET_MERC = 5,
	CATSIM_PRESET_PSYCLOPS = 6
};

typedef struct CatSimArena CatSimArena;

typedef struct CatSimVec3 {
	float x;
	float y;
	float z;
} CatSimVec3;

typedef struct CatSimControls {
	float throttle;
	float steer;
	float pitch;
	float yaw;
	float roll;
	bool jump;
	bool boost;
	bool handbrake;
} CatSimControls;

typedef struct CatSimCarSpec {
	/* A CATSIM_PRESET_ value. */
	uint8_t preset;

	/* 0 blue, 1 orange. */
	uint8_t team;
} CatSimCarSpec;

/* A car in RocketSim's field meanings, positions and velocities in Unreal units. */
typedef struct CatSimCarState {
	CatSimVec3 pos;
	CatSimVec3 forward;
	CatSimVec3 right;
	CatSimVec3 up;
	CatSimVec3 vel;
	CatSimVec3 ang_vel;
	bool is_on_ground;

	/* RocketSim's wheel order: front left, front right, back left, back right. */
	bool wheels_with_contact[4];

	bool has_jumped;
	bool has_double_jumped;
	bool has_flipped;
	CatSimVec3 flip_rel_torque;
	bool is_jumping;
	float jump_time;
	bool is_flipping;

	/* Seconds since the flip began, counted on after its torque ends until the car lands. */
	float flip_time;

	float air_time_since_jump;

	/* 0 to 100. */
	float boost;

	bool is_boosting;
	float boosting_time;
	float time_since_boosted;
	bool is_supersonic;
	float handbrake_val;
	bool is_auto_flipping;
	float auto_flip_timer;
	float auto_flip_torque_scale;
	bool has_world_contact;
	CatSimVec3 world_contact_normal;

	/* The car it bumped while the cooldown runs, or -1. */
	int32_t bump_victim;

	float bump_cooldown_timer;
	bool is_demoed;
	float demo_respawn_timer;
	CatSimControls last_controls;
} CatSimCarState;

typedef struct CatSimBallState {
	CatSimVec3 pos;
	CatSimVec3 forward;
	CatSimVec3 right;
	CatSimVec3 up;
	CatSimVec3 vel;
	CatSimVec3 ang_vel;
} CatSimBallState;

typedef struct CatSimPadConfig {
	CatSimVec3 pos;
	bool is_big;
} CatSimPadConfig;

typedef struct CatSimPadState {
	bool is_active;

	/* Seconds until a taken pad is back. */
	float cooldown;
} CatSimPadState;

/* What one car did during a tick. */
typedef struct CatSimCarTick {
	bool touched_ball;
	bool is_on_ground;

	/* The car it bumped or demolished this tick, or -1. */
	int32_t bump_victim;

	bool bump_is_demo;
} CatSimCarTick;

typedef struct CatSimTick {
	/* The team that scored this tick (0 blue, 1 orange), or -1. */
	int32_t goal_team;

	/* The ball when the tick began. A goal takes the ball away, so this is its last state then. */
	CatSimBallState ball_before;
} CatSimTick;

/*
 * Loads catSim's game data from the folder its dumper wrote. Call once before the first arena.
 * Returns false with a message in `error` when the folder or a file in it is missing or unreadable.
 */
bool catsim_init(const char* data_dir, char* error, size_t error_len);

/*
 * catsim_pad_layout and the functions that use a made arena return false when they failed, except where a comment says otherwise.
 * An arena that failed may hold a half-finished tick, so free it.
 */

/* Why the last of those calls that failed on this thread did. Valid until the thread's next failure. */
const char* catsim_last_error(void);

/* sizeof(CatSimCarState) as the library was built, for the caller to check against this header. */
size_t catsim_car_state_size(void);

/* Makes a soccar arena with these cars, at a kickoff from seed 0. Returns null with a message in `error` on failure. */
CatSimArena* catsim_arena_new(const CatSimCarSpec* cars, size_t num_cars, char* error, size_t error_len);
void catsim_arena_free(CatSimArena* arena);

/* Cars to kickoff spots chosen from `seed`, the ball to the middle, pads full. */
bool catsim_arena_kickoff(CatSimArena* arena, uint64_t seed);

/* Runs one tick. `controls` and `car_ticks` hold one entry per car. */
bool catsim_arena_step(CatSimArena* arena, const CatSimControls* controls, CatSimCarTick* car_ticks, CatSimTick* tick);

bool catsim_arena_get_car(const CatSimArena* arena, size_t car, CatSimCarState* out);

/* Sets a car. What a state has no field for carries over from the car as it is. */
bool catsim_arena_set_car(CatSimArena* arena, size_t car, const CatSimCarState* state);

/* Returns 1 with the ball in `out`, 0 while there is no ball (after a goal until the ball is set or a kickoff), or -1 on failure. */
int32_t catsim_arena_get_ball(const CatSimArena* arena, CatSimBallState* out);

/* Sets the ball, and ends the wait after a goal. */
bool catsim_arena_set_ball(CatSimArena* arena, const CatSimBallState* state);

/* The standard soccar pads, CATSIM_NUM_PADS of them, in the order every pad function uses. Call after catsim_init. */
bool catsim_pad_layout(CatSimPadConfig* out);
bool catsim_arena_get_pads(const CatSimArena* arena, CatSimPadState* out);

/* Makes a pad available, or taken with `cooldown` seconds left. */
bool catsim_arena_set_pad(CatSimArena* arena, size_t pad, bool is_active, float cooldown);

/*
 * The ball's path from `start` with no cars, one state per tick into `out`.
 * A goal doesn't stop it: the ball flies on into the net, and the caller reads a goal from its position.
 */
bool catsim_arena_predict_ball(CatSimArena* arena, const CatSimBallState* start, size_t num_ticks, CatSimBallState* out);

#ifdef __cplusplus
}
#endif

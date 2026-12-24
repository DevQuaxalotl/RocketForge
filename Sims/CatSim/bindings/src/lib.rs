//! C interface to catSim for RocketForge's catSim engine. See include/catsim_ffi.h.
//!
//! catSim has no C API of its own; its RocketSim-style API is a Python wrapper over a native arena.
//! This crate does the wrapper's job for C++: one arena, states in RocketSim's field meanings and units.
//! The field meanings follow catSim's docs/API.md, "RocketSim v3's CarState in catSim's terms".
#![deny(unsafe_op_in_unsafe_fn)]

use catsim::adapter;
use catsim::game::arena::{Arena, Phase, RoundConfig};
use catsim::game::car::VehicleInputs;
use catsim::game::config::{BodySpawn, Preset, body_spawn, preset};
use catsim::game::hidden::{BodyState, Clock, WheelGround};
use catsim::game::pads::{NUM_PADS, Pad};
use catsim::game::rb_state::RbState;
use catsim::math::{Mat3, Vec3, v3};
use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Bullet units per Unreal unit: catSim holds bodies in Bullet units, RocketForge in Unreal units.
const BT_PER_UU: f32 = 0.02;
const UU_PER_BT: f32 = 50.0;
const TICK_TIME: f32 = 1.0 / 120.0;

/// Seconds after a bump before the same car can be bumped again.
const BUMP_COOLDOWN: f32 = 0.25;

/// Seconds a dodge's torque lasts.
const DODGE_TORQUE_TIME: f32 = 0.65;

/// A component clock for something that last happened too long ago to matter.
/// A clock near zero opens the dodge window and locks air control, as a move that just ended does.
const LONG_AGO: f32 = 100.0;

/// include/catsim_ffi.h sizes its pad buffers with CATSIM_NUM_PADS, which is this number.
const _: () = assert!(NUM_PADS == 34);

/// catSim's wheel `w` is RocketSim's wheel `WHEEL_FROM_ROCKETSIM[w]`: left and right are swapped.
const WHEEL_FROM_ROCKETSIM: [usize; 4] = [1, 0, 3, 2];

/// The car presets RocketSim ships, by catSim's name, in the order of include/catsim_ffi.h's CATSIM_PRESET_ values.
const PRESET_NAMES: [&str; 7] = ["Octane", "MuscleCar", "Darkcar", "LongCar", "Hybrid", "Merc", "Psyclops"];

static DATA_DIR: OnceLock<PathBuf> = OnceLock::new();

thread_local! {
    /// What catsim_last_error returns: why this thread's last arena call failed.
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct CatSimVec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl From<Vec3> for CatSimVec3 {
    fn from(v: Vec3) -> Self {
        Self { x: v.x, y: v.y, z: v.z }
    }
}

impl From<CatSimVec3> for Vec3 {
    fn from(v: CatSimVec3) -> Self {
        v3(v.x, v.y, v.z)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct CatSimControls {
    pub throttle: f32,
    pub steer: f32,
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
    pub jump: bool,
    pub boost: bool,
    pub handbrake: bool,
}

impl CatSimControls {
    fn row(&self) -> [f32; 8] {
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        [self.throttle, self.steer, self.pitch, self.yaw, self.roll, flag(self.jump), flag(self.boost), flag(self.handbrake)]
    }

    fn from_row(r: &[f32; 8]) -> Self {
        Self {
            throttle: r[0],
            steer: r[1],
            pitch: r[2],
            yaw: r[3],
            roll: r[4],
            jump: r[5] > 0.5,
            boost: r[6] > 0.5,
            handbrake: r[7] > 0.5,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct CatSimCarSpec {
    /// A CATSIM_PRESET_ value.
    pub preset: u8,
    /// 0 blue, 1 orange.
    pub team: u8,
}

/// A car in RocketSim's field meanings, positions and velocities in Unreal units.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct CatSimCarState {
    pub pos: CatSimVec3,
    pub forward: CatSimVec3,
    pub right: CatSimVec3,
    pub up: CatSimVec3,
    pub vel: CatSimVec3,
    pub ang_vel: CatSimVec3,
    pub is_on_ground: bool,
    /// RocketSim's wheel order: front left, front right, back left, back right.
    pub wheels_with_contact: [bool; 4],
    pub has_jumped: bool,
    pub has_double_jumped: bool,
    pub has_flipped: bool,
    pub flip_rel_torque: CatSimVec3,
    pub is_jumping: bool,
    pub jump_time: f32,
    pub is_flipping: bool,
    /// Seconds since the flip began, counted on after its torque ends until the car lands.
    pub flip_time: f32,
    pub air_time_since_jump: f32,
    /// 0 to 100.
    pub boost: f32,
    pub is_boosting: bool,
    pub boosting_time: f32,
    pub time_since_boosted: f32,
    pub is_supersonic: bool,
    pub handbrake_val: f32,
    pub is_auto_flipping: bool,
    pub auto_flip_timer: f32,
    pub auto_flip_torque_scale: f32,
    pub has_world_contact: bool,
    pub world_contact_normal: CatSimVec3,
    /// The car it bumped while the cooldown runs, or -1.
    pub bump_victim: i32,
    pub bump_cooldown_timer: f32,
    pub is_demoed: bool,
    pub demo_respawn_timer: f32,
    pub last_controls: CatSimControls,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct CatSimBallState {
    pub pos: CatSimVec3,
    pub forward: CatSimVec3,
    pub right: CatSimVec3,
    pub up: CatSimVec3,
    pub vel: CatSimVec3,
    pub ang_vel: CatSimVec3,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct CatSimPadConfig {
    pub pos: CatSimVec3,
    pub is_big: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct CatSimPadState {
    pub is_active: bool,
    /// Seconds until a taken pad is back.
    pub cooldown: f32,
}

/// What one car did during a tick.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct CatSimCarTick {
    pub touched_ball: bool,
    pub is_on_ground: bool,
    /// The car it bumped or demolished this tick, or -1.
    pub bump_victim: i32,
    pub bump_is_demo: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct CatSimTick {
    /// The team that scored this tick (0 blue, 1 orange), or -1.
    pub goal_team: i32,
    /// The ball when the tick began. A goal takes the ball away, so this is its last state then.
    pub ball_before: CatSimBallState,
}

pub struct CatSimArena {
    arena: Arena,
    /// Ball-only; made on the first prediction.
    predictor: Option<Arena>,
}

fn write_error(error: *mut c_char, error_len: usize, message: &str) {
    if error.is_null() || error_len == 0 {
        return;
    }

    let bytes = message.as_bytes();
    let n = bytes.len().min(error_len - 1);
    // SAFETY: the caller gives a writable buffer of error_len bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), error.cast::<u8>(), n);
        *error.add(n) = 0;
    }
}

/// Runs `f`, turning a panic into an error, since a panic that reached the C++ caller would end the process.
fn caught<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|panic| {
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("its message is on stderr");

        Err(format!("catSim panicked: {message}"))
    })
}

/// Runs `f`, turning an error or a panic into a message in the caller's buffer.
fn guarded<T>(error: *mut c_char, error_len: usize, f: impl FnOnce() -> Result<T, String>) -> Option<T> {
    caught(f).inspect_err(|message| write_error(error, error_len, message)).ok()
}

/// Runs `f`, turning an error or a panic into this thread's catsim_last_error.
fn recorded<T>(f: impl FnOnce() -> Result<T, String>) -> Option<T> {
    caught(f)
        .inspect_err(|message| {
            // Without its NUL bytes, a message is always a valid C string.
            let text = CString::new(message.replace('\0', " ")).unwrap_or_default();
            LAST_ERROR.with(|last| *last.borrow_mut() = text);
        })
        .ok()
}

/// Runs `f`, which can fail only by panicking, and returns whether it finished.
fn finished(f: impl FnOnce()) -> bool {
    recorded(|| {
        f();
        Ok(())
    })
    .is_some()
}

fn soccar_dir(dir: &Path) -> PathBuf {
    if dir.join("soccar").is_dir() { dir.join("soccar") } else { dir.to_path_buf() }
}

/// A preset as catSim's own arena setup finds one: a car body of that name first, which also carries its spawn pose.
fn find_preset(name: &str) -> Option<(&'static Preset, Option<&'static BodySpawn>)> {
    if let Some(body) = body_spawn(name) {
        return preset(body.preset).map(|p| (p, Some(body)));
    }

    preset(name).map(|p| (p, None))
}

fn round_config() -> RoundConfig {
    RoundConfig { countdown_ticks: 0, post_goal_time: 3.0, match_seconds: None }
}

fn basis(forward: CatSimVec3, right: CatSimVec3, up: CatSimVec3) -> Mat3 {
    Mat3 { r: [v3(forward.x, right.x, up.x), v3(forward.y, right.y, up.y), v3(forward.z, right.z, up.z)] }
}

fn scaled(v: Vec3, k: f32) -> Vec3 {
    v3(v.x * k, v.y * k, v.z * k)
}

/// Puts every car on a kickoff spot and the ball in the middle, as catSim's own arena setup does,
/// and leaves the round running: cars drive, goals and restarts wait for the caller.
fn kickoff(a: &mut Arena, seed: u64) {
    // The spots come from the arena's xorshift state, which must not be zero. The constants are splitmix64's.
    let mixed = (seed ^ 0x9e37_79b9_7f4a_7c15).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    a.rng = mixed | 1;

    a.start_at_drop(None);
    let idle = vec![VehicleInputs::default(); a.players.len()];
    for _ in 0..2 {
        a.frame(&idle, 1);
    }

    a.phase = Phase::Active;
    a.ball_held_2d = false;
    a.scripted = true;
    a.rule_respawns = true;
    for p in &mut a.players {
        if let Some(c) = p.car.as_mut() {
            c.driving = true;
            c.dodge.c.time = 0.0;
        }
    }
}

/// Ends the wait after a goal, which catSim otherwise holds until its own kickoff restart.
fn resume_round(a: &mut Arena) {
    a.explosion = None;
    a.phase = Phase::Active;
    a.ball_held_2d = false;
}

fn read_car(a: &Arena, i: usize) -> CatSimCarState {
    let mut s = CatSimCarState {
        forward: CatSimVec3 { x: 1.0, y: 0.0, z: 0.0 },
        right: CatSimVec3 { x: 0.0, y: 1.0, z: 0.0 },
        up: CatSimVec3 { x: 0.0, y: 0.0, z: 1.0 },
        bump_victim: -1,
        ..Default::default()
    };
    let p = &a.players[i];
    let (Some(body), Some(h)) = (a.car_body(i), a.car_hidden(i)) else {
        // A demolished car has no body until it respawns; it reads where it will spawn, or else where it was.
        s.is_demoed = true;
        s.demo_respawn_timer = p.respawn_left;
        s.pos = p.pending_spawn.map_or(p.actor_loc, |(spot, _)| spot).into();

        return s;
    };

    s.pos = scaled(body.origin, UU_PER_BT).into();
    s.forward = body.basis.col(0).into();
    s.right = body.basis.col(1).into();
    s.up = body.basis.col(2).into();
    s.vel = scaled(body.lin_vel, UU_PER_BT).into();
    s.ang_vel = body.ang_vel.into();

    s.is_on_ground = h.on_ground;
    for (w, wheel) in h.wheels.iter().enumerate() {
        s.wheels_with_contact[WHEEL_FROM_ROCKETSIM[w]] = wheel.contact;
    }

    // catSim keeps the game's two flags: `jumped` for any jump, double jump or dodge, `double_jumped` for the last two.
    // Which of the two it was shows in the clocks: the dodge's changed last when the car dodged.
    let flipped = h.double_jumped && (h.dodge.active || h.dodge.time < h.double_jump.time);
    s.has_jumped = h.jumped;
    s.has_double_jumped = h.double_jumped && !flipped;
    s.has_flipped = flipped;
    s.flip_rel_torque = v3(-h.dodge_direction.y, h.dodge_direction.x, 0.0).into();
    s.is_jumping = h.jump.active;
    s.jump_time = if h.jump.active { h.jump.time } else { 0.0 };
    s.is_flipping = h.dodge.active;
    s.flip_time = match (h.dodge.active, flipped) {
        (true, _) => h.dodge.time,
        (false, true) => DODGE_TORQUE_TIME + h.dodge.time,
        (false, false) => 0.0,
    };
    s.air_time_since_jump = if h.jumped && !h.jump.active && !h.on_ground { h.jump.time } else { 0.0 };

    s.boost = h.boost_amount * 100.0;
    s.is_boosting = h.boost.active;
    s.boosting_time = if h.boost.active { h.boost.time } else { 0.0 };
    s.time_since_boosted = if h.boost.active { 0.0 } else { h.boost.time };
    s.is_supersonic = h.supersonic;
    s.handbrake_val = h.handbrake;

    s.is_auto_flipping = h.auto_flip.active;
    s.auto_flip_timer = if h.auto_flip.active { (h.auto_flip_duration - h.auto_flip.time).max(0.0) } else { 0.0 };
    s.auto_flip_torque_scale = match (h.auto_flip.active, h.auto_flip_right) {
        (false, _) => 0.0,
        (true, true) => 1.0,
        (true, false) => -1.0,
    };

    s.has_world_contact = h.world_contact;
    s.world_contact_normal = h.world_contact_normal.into();

    let cooldown = BUMP_COOLDOWN - (a.physics_time() - h.bump_time);
    if let Some(victim) = h.bump_victim.filter(|_| cooldown > 0.0) {
        s.bump_victim = victim as i32;
        s.bump_cooldown_timer = cooldown;
    }

    s.last_controls = CatSimControls::from_row(&h.held_input);

    s
}

fn write_car(a: &mut Arena, i: usize, s: &CatSimCarState) {
    if s.is_demoed {
        a.set_car_demolished(i, s.demo_respawn_timer);
        a.players[i].actor_loc = s.pos.into();
        return;
    }

    let body = BodyState {
        origin: scaled(s.pos.into(), BT_PER_UU),
        basis: basis(s.forward, s.right, s.up),
        lin_vel: scaled(s.vel.into(), BT_PER_UU),
        ang_vel: s.ang_vel.into(),
        asleep: false,
        deactivation_time: 0.0,
    };
    if a.players[i].car.is_none() {
        // A demolished car gets a new body first.
        let spot = RbState { location: s.pos.into(), ..RbState::default() };
        a.set_car_fresh(i, &spot, 0.0);
    }
    a.set_car_body(i, &body);

    // The pads the car stood on where it was, which would otherwise give it their boost on the next tick.
    a.players[i].touching = 0;

    // What a state has no field for carries over from the car as it is.
    let Some(mut h) = a.car_hidden(i) else { return };
    h.driving = true;
    h.on_ground = s.is_on_ground;
    h.jumped = s.has_jumped || s.has_double_jumped || s.has_flipped;
    h.double_jumped = s.has_double_jumped || s.has_flipped;
    if h.supersonic != s.is_supersonic {
        h.supersonic = s.is_supersonic;
        h.supersonic_time = 0.0;
    }

    h.jump = match (s.is_jumping, h.jumped) {
        (true, _) => Clock { active: true, time: s.jump_time },
        (false, true) => Clock { active: false, time: s.air_time_since_jump },
        (false, false) => Clock { active: false, time: LONG_AGO },
    };
    h.jump_released = s.is_jumping && !s.last_controls.jump;

    h.dodge = match (s.is_flipping, s.has_flipped) {
        (true, _) => Clock { active: true, time: s.flip_time },
        (false, true) => Clock { active: false, time: (s.flip_time - DODGE_TORQUE_TIME).max(0.0) },
        (false, false) => Clock { active: false, time: LONG_AGO },
    };
    h.double_jump = Clock { active: false, time: if s.has_double_jumped && !s.has_flipped { 0.0 } else { LONG_AGO } };
    if s.flip_rel_torque.x != 0.0 || s.flip_rel_torque.y != 0.0 {
        if let Some((torque, direction)) = a.dodge_from_input(i, s.flip_rel_torque.y, -s.flip_rel_torque.x) {
            h.dodge_torque = torque;
            h.dodge_direction = direction;
        }
    }

    if s.is_auto_flipping {
        // catSim counts an automatic flip up to its duration; a state gives the time left.
        h.auto_flip = Clock { active: true, time: TICK_TIME };
        h.auto_flip_duration = s.auto_flip_timer + TICK_TIME;
        h.auto_flip_right = s.auto_flip_torque_scale > 0.0;
    } else {
        h.auto_flip.active = false;
    }

    // A state that isn't boosting and gives no time since it last did never boosted, as far as the state says.
    h.boost = match (s.is_boosting, s.time_since_boosted > 0.0) {
        (true, _) => Clock { active: true, time: s.boosting_time },
        (false, true) => Clock { active: false, time: s.time_since_boosted },
        (false, false) => Clock { active: false, time: LONG_AGO },
    };
    h.boost_amount = (s.boost / 100.0).clamp(0.0, 1.0);
    h.handbrake = s.handbrake_val;
    h.held_input = s.last_controls.row();

    // A state says which wheels touch, not what they touch: the arena, along the car's own up.
    for (w, wheel) in h.wheels.iter_mut().enumerate() {
        wheel.contact = s.wheels_with_contact[WHEEL_FROM_ROCKETSIM[w]];
        wheel.normal = s.up.into();
        wheel.ground = WheelGround::Arena;
    }
    h.world_contact = s.has_world_contact;
    h.world_contact_normal = s.world_contact_normal.into();

    if s.bump_victim >= 0 && s.bump_cooldown_timer > 0.0 {
        h.bump_victim = Some(s.bump_victim as usize);
        h.bump_time = a.physics_time() - (BUMP_COOLDOWN - s.bump_cooldown_timer);
    } else {
        h.bump_victim = None;
        h.bump_time = -10.0;
    }

    a.set_car_hidden(i, &h);
}

fn read_ball(a: &Arena) -> Option<CatSimBallState> {
    let body = a.ball_body()?;

    Some(CatSimBallState {
        pos: scaled(body.origin, UU_PER_BT).into(),
        forward: body.basis.col(0).into(),
        right: body.basis.col(1).into(),
        up: body.basis.col(2).into(),
        vel: scaled(body.lin_vel, UU_PER_BT).into(),
        ang_vel: body.ang_vel.into(),
    })
}

fn write_ball(a: &mut Arena, s: &CatSimBallState) {
    let body = BodyState {
        origin: scaled(s.pos.into(), BT_PER_UU),
        basis: basis(s.forward, s.right, s.up),
        lin_vel: scaled(s.vel.into(), BT_PER_UU),
        ang_vel: s.ang_vel.into(),
        asleep: false,
        deactivation_time: 0.0,
    };

    // Makes a ball first when a goal's explosion took it.
    a.set_ball_body(&body);
}

/// Loads catSim's game data from the folder its dumper wrote. Call once before the first arena.
/// Returns false with a message in `error` when the folder or a file in it is missing or unreadable.
///
/// # Safety
/// `data_dir` is a NUL-terminated UTF-8 path; `error` is null or writable for `error_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_init(data_dir: *const c_char, error: *mut c_char, error_len: usize) -> bool {
    guarded(error, error_len, || {
        // SAFETY: the caller gives a NUL-terminated string.
        let text = unsafe { CStr::from_ptr(data_dir) }.to_str().map_err(|_| "the data folder's path is not UTF-8".to_owned())?;
        let dir = soccar_dir(Path::new(text));
        catsim::data::load(&dir).map_err(|e| e.to_string())?;
        catsim::bt::bvh::soccar_meshes(&dir).map_err(|e| e.to_string())?;
        for name in PRESET_NAMES {
            find_preset(name).ok_or_else(|| format!("the game data has no car preset named {name}"))?;
        }

        let _ = DATA_DIR.set(dir);
        Ok(())
    })
    .is_some()
}

/// Why the last call that failed on this thread did, of those without an error buffer. Valid until the thread's next failure.
#[unsafe(no_mangle)]
pub extern "C" fn catsim_last_error() -> *const c_char {
    LAST_ERROR.with(|last| last.borrow().as_ptr())
}

/// The size of CatSimCarState as this library was built, for the caller to check against its header.
#[unsafe(no_mangle)]
pub extern "C" fn catsim_car_state_size() -> usize {
    std::mem::size_of::<CatSimCarState>()
}

/// Makes a soccar arena with these cars, at a kickoff from seed 0. Returns null with a message in `error` on failure.
///
/// # Safety
/// `cars` points to `num_cars` specs; `error` is null or writable for `error_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_arena_new(
    cars: *const CatSimCarSpec,
    num_cars: usize,
    error: *mut c_char,
    error_len: usize,
) -> *mut CatSimArena {
    let made = guarded(error, error_len, || {
        let dir = DATA_DIR.get().ok_or_else(|| "catSim's game data is not loaded".to_owned())?;
        // SAFETY: the caller gives num_cars specs.
        let specs = if num_cars == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(cars, num_cars) } };

        let mut presets = Vec::new();
        let mut bodies = Vec::new();
        for spec in specs {
            let name = PRESET_NAMES.get(spec.preset as usize).ok_or_else(|| format!("no car preset {}", spec.preset))?;
            let (preset, body) = find_preset(name).ok_or_else(|| format!("the game data has no car preset named {name}"))?;
            presets.push((preset, spec.team.min(1)));
            bodies.push(body);
        }

        let mut arena = Arena::new(&presets, dir, round_config()).map_err(|e| e.to_string())?;
        for (player, body) in arena.players.iter_mut().zip(bodies) {
            if let Some(body) = body {
                player.body = body;
            }
        }

        kickoff(&mut arena, 0);

        Ok(Box::into_raw(Box::new(CatSimArena { arena, predictor: None })))
    });

    made.unwrap_or(std::ptr::null_mut())
}

/// # Safety
/// `arena` came from catsim_arena_new and is not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_arena_free(arena: *mut CatSimArena) {
    if !arena.is_null() {
        // SAFETY: the caller gives a pointer from catsim_arena_new.
        // A destructor has no one to report a failure to, so whether it finished doesn't matter.
        let _ = finished(|| drop(unsafe { Box::from_raw(arena) }));
    }
}

/// Cars to kickoff spots chosen from `seed`, the ball to the middle, pads full.
///
/// # Safety
/// `arena` came from catsim_arena_new.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_arena_kickoff(arena: *mut CatSimArena, seed: u64) -> bool {
    // SAFETY: the caller gives a live arena.
    finished(|| kickoff(unsafe { &mut (*arena).arena }, seed))
}

/// Runs one tick with one control row per car, and reports what happened in it.
///
/// # Safety
/// `arena` came from catsim_arena_new; `controls` and `car_ticks` each point to one entry per car.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_arena_step(
    arena: *mut CatSimArena,
    controls: *const CatSimControls,
    car_ticks: *mut CatSimCarTick,
    tick: *mut CatSimTick,
) -> bool {
    finished(|| {
        // SAFETY: the caller gives a live arena, one entry per car in each array and a writable tick.
        let a = unsafe { &mut (*arena).arena };
        let n = a.players.len();
        let (controls, car_ticks) = if n == 0 {
            (&[][..], &mut [][..])
        } else {
            unsafe { (std::slice::from_raw_parts(controls, n), std::slice::from_raw_parts_mut(car_ticks, n)) }
        };

        let made = step(a, controls, car_ticks);
        unsafe { *tick = made };
    })
}

fn step(a: &mut Arena, controls: &[CatSimControls], car_ticks: &mut [CatSimCarTick]) -> CatSimTick {
    let inputs: Vec<VehicleInputs> = controls.iter().map(|c| adapter::input_from_row(&c.row())).collect();
    let ball_before = read_ball(a).unwrap_or_default();

    a.frame(&inputs, 1);

    // catSim holds the round after a goal while the goal's explosion pushes the cars and no demolished car respawns.
    // RocketForge sets the next state itself, so the round goes on at once; the ball is gone, so no second goal can follow.
    if a.goal_scored_this_tick.is_some() {
        resume_round(a);
    }

    let mut demolished: Vec<usize> = a.players.iter().enumerate().filter(|(_, p)| p.events.demoed).map(|(j, _)| j).collect();
    for (i, out) in car_ticks.iter_mut().enumerate() {
        let p = &a.players[i];
        let events = p.events;
        *out = CatSimCarTick {
            // catSim's own event fires only when a contact begins; RocketForge counts every tick of a contact.
            touched_ball: events.touched_ball || p.last_ball_touch_frame == a.physics_frame,
            is_on_ground: p.car.as_ref().is_some_and(|c| c.on_ground),
            bump_victim: -1,
            bump_is_demo: false,
        };

        if events.demo_inflicted {
            // A demolition names no victim, so it is taken to be the nearest opponent demolished this tick.
            // A car that demolishes two in one tick reports one, and a bump of its own in that tick isn't reported.
            let distance = |j: &usize| {
                let to = a.players[*j].actor_loc;
                (to.x - p.actor_loc.x).powi(2) + (to.y - p.actor_loc.y).powi(2) + (to.z - p.actor_loc.z).powi(2)
            };
            let nearest = (0..demolished.len())
                .filter(|at| a.players[demolished[*at]].team != p.team)
                .min_by(|x, y| distance(&demolished[*x]).total_cmp(&distance(&demolished[*y])));
            if let Some(at) = nearest {
                out.bump_victim = demolished.remove(at) as i32;
                out.bump_is_demo = true;
            }
        } else if events.bump_inflicted {
            out.bump_victim = p.last_hit_car.map_or(-1, |j| j as i32);
        }
    }

    CatSimTick { goal_team: a.goal_scored_this_tick.map_or(-1, i32::from), ball_before }
}

/// # Safety
/// `arena` came from catsim_arena_new, `car` is below its car count, `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_arena_get_car(arena: *const CatSimArena, car: usize, out: *mut CatSimCarState) -> bool {
    // SAFETY: the caller gives a live arena and a writable state.
    finished(|| unsafe { *out = read_car(&(*arena).arena, car) })
}

/// Sets a car. What a state has no field for carries over from the car as it is.
///
/// # Safety
/// `arena` came from catsim_arena_new, `car` is below its car count, `state` is readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_arena_set_car(arena: *mut CatSimArena, car: usize, state: *const CatSimCarState) -> bool {
    // SAFETY: the caller gives a live arena and a readable state.
    finished(|| unsafe { write_car(&mut (*arena).arena, car, &*state) })
}

/// Returns 1 with the ball in `out`, 0 while there is no ball (after a goal until the ball is set or a kickoff), or -1 on failure.
///
/// # Safety
/// `arena` came from catsim_arena_new, `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_arena_get_ball(arena: *const CatSimArena, out: *mut CatSimBallState) -> i32 {
    // SAFETY: the caller gives a live arena and a writable state.
    recorded(|| {
        let ball = read_ball(unsafe { &(*arena).arena });
        if let Some(ball) = ball {
            unsafe { *out = ball };
        }

        Ok(i32::from(ball.is_some()))
    })
    .unwrap_or(-1)
}

/// Sets the ball, and ends the wait after a goal.
///
/// # Safety
/// `arena` came from catsim_arena_new, `state` is readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_arena_set_ball(arena: *mut CatSimArena, state: *const CatSimBallState) -> bool {
    finished(|| {
        // SAFETY: the caller gives a live arena and a readable state.
        let a = unsafe { &mut (*arena).arena };
        write_ball(a, unsafe { &*state });
        resume_round(a);
    })
}

/// The standard soccar pads, in the order every pad function uses.
///
/// # Safety
/// `out` is writable for CATSIM_NUM_PADS entries. Call after catsim_init.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_pad_layout(out: *mut CatSimPadConfig) -> bool {
    finished(|| {
        // SAFETY: the caller gives CATSIM_NUM_PADS entries.
        let out = unsafe { std::slice::from_raw_parts_mut(out, NUM_PADS) };
        for ((slot, pos), big) in out.iter_mut().zip(adapter::pad_positions()).zip(adapter::pad_is_big()) {
            *slot = CatSimPadConfig { pos: v3(pos[0], pos[1], pos[2]).into(), is_big: big };
        }
    })
}

/// # Safety
/// `arena` came from catsim_arena_new, `out` is writable for CATSIM_NUM_PADS entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_arena_get_pads(arena: *const CatSimArena, out: *mut CatSimPadState) -> bool {
    finished(|| {
        // SAFETY: the caller gives a live arena and CATSIM_NUM_PADS entries.
        let (a, out) = unsafe { (&(*arena).arena, std::slice::from_raw_parts_mut(out, NUM_PADS)) };
        for (slot, pad) in out.iter_mut().zip(a.pads.pads.iter()) {
            *slot = CatSimPadState { is_active: !pad.picked_up, cooldown: if pad.picked_up { pad.respawn_left } else { 0.0 } };
        }
    })
}

/// Makes a pad available, or taken with `cooldown` seconds left.
///
/// # Safety
/// `arena` came from catsim_arena_new, `pad` is below CATSIM_NUM_PADS.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_arena_set_pad(arena: *mut CatSimArena, pad: usize, is_active: bool, cooldown: f32) -> bool {
    finished(|| {
        // SAFETY: the caller gives a live arena.
        let a = unsafe { &mut (*arena).arena };
        a.pads.pads[pad] = Pad::cooldown(if is_active { 0.0 } else { cooldown });
    })
}

/// The ball's path from `start` with no cars, one state per tick into `out`.
/// A goal doesn't stop it: the ball flies on into the net, and the caller reads a goal from its position.
///
/// # Safety
/// `arena` came from catsim_arena_new, `start` is readable, `out` is writable for `num_ticks` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn catsim_arena_predict_ball(
    arena: *mut CatSimArena,
    start: *const CatSimBallState,
    num_ticks: usize,
    out: *mut CatSimBallState,
) -> bool {
    finished(|| {
        // SAFETY: the caller gives a live arena, a readable start and num_ticks entries.
        let (owner, start, out) = unsafe { (&mut *arena, &*start, std::slice::from_raw_parts_mut(out, num_ticks)) };
        predict_ball(owner, start, out);
    })
}

fn predict_ball(owner: &mut CatSimArena, start: &CatSimBallState, out: &mut [CatSimBallState]) {
    let a = owner.predictor.get_or_insert_with(|| {
        let dir = DATA_DIR.get().expect("an arena exists, so the data is loaded");
        let config = RoundConfig { post_goal_time: f32::MAX, ..round_config() };
        let mut a = Arena::new(&[], dir, config).expect("the main arena loaded the same data");
        a.start_at_drop(None);
        a
    });

    // The round is held ended, as catSim's own prediction does, so no goal takes the ball away.
    a.phase = Phase::Ended;
    a.ball_held_2d = false;
    a.scripted = true;
    a.explosion = None;
    for id in a.world.cw.manifolds().to_vec() {
        a.world.cw.dispatcher.clear_manifold(id);
    }
    write_ball(a, start);

    for slot in out.iter_mut() {
        a.phase = Phase::Ended;
        a.explosion = None;
        a.frame(&[], 1);
        *slot = read_ball(a).expect("a prediction keeps its ball");
    }
}

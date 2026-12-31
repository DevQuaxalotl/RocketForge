# Networking format

Send the game state to the renderer as JSON, over its UDP socket.
The default port of RocketSimVis is `9273`.

Some JSON fields are optional.

The format of the game state, in pseudo-JSON, is as follows:

```
# Physics state
{ 
	"pos": [ <x>, <y>, <z> ],
	
	OPTIONAL "forward": [ <x>, <y>, <z> ], # Forward direction as a normalized vector
	OPTIONAL "up": [ <x>, <y>, <z> ], # Upward direction as a normalized vector
	# NOTE: If rotation ("forward" and "up") are not provided, 
	#       the visualizer will track its own internal rotation for the object, 
	#       and update it with "ang_vel" every frame
	
	"vel": [ <x>, <y>, <z> ],
	"ang_vel": [ <x>, <y>, <z> ]
}
```

```
{
	"ball_phys": <physics state>,
	
	"cars": [
		{ # Example car
			"team_num": <0 or 1>, # Blue = 0, orange = 1
			
			"phys": <physics state>,
			
			OPTIONAL "controls": { 
				"throttle": <v>, "seer": <v>, 
				"pitch": <v>, "yaw": <v>, "roll": <v>, 
				"boost": <v>, "jump": <v>, "handbrake": <v>, 
			},
			
			"boost_amount": <v> (from 0 to 1),
			"on_ground": <bool>,
			OPTIONAL "has_flipped_or_double_jumped": <bool>,
			"is_demoed": <bool>
		}
	],
	
	# Use this to change the locations and number of boost pads
	# If you never set this, the visualizer will use the soccar boost locations with RLGym/RLBot ordering
	OPTIONAL "boost_pad_locations": [ [<x>, <y>, <z>], [<x>, <y>, <z>], ... ],
	
	# If you don't provide this, no boost pads will be rendered
	OPTIONAL "boost_pad_states": [ <bool>, <bool>, ... ]
}
```

## RocketForge extensions

The render packet, which the trainer sends to the viewer on port 9273, has the following optional fields:

| Field | Type | Meaning |
|---|---|---|
| `spectate_car_id` | int | Index into `cars` of the player that the camera follows. It isn't a car ID. |
| `context_label` | string | Extra overlay line, for example the static opponent. |
| `debug` | object | Reward debug snapshot. |
| `game_speed` | float | Current render speed multiplier. |
| `paused` | bool | Whether the render loop is paused. |

The viewer sends the following control commands to the trainer, as UDP JSON to `127.0.0.1:9274`:

| Command | Payload | Effect |
|---|---|---|
| `{"cmd":"focus_set","index":N}` | player index | Focuses the camera and reward sampling on player N (clamped). |
| `{"cmd":"speed_step","dir":1}` | `1` or `-1` | Moves to the next speed preset up or down. |
| `{"cmd":"speed_reset"}` | None | Resets the speed to 1x. |
| `{"cmd":"pause_toggle"}` | None | Pauses or resumes. |

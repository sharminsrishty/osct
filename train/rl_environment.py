"""
Phase 3C: RL Environment for Story Generation
Gym environment where RL agent chooses DSL actions to maximize hardness
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import yaml
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from dsl_extended import ExtendedToMDSL
from question_generator import ToMQuestionGenerator
from surrogate.inference import ToMInference

class DynamicRewardScheduler:
    """
    Manages dynamic reward weights (Curriculum Learning).
    Shifts focus from Validity -> Diversity -> Hardness over time.
    """
    def __init__(self, total_steps, config):
        self.total_steps = total_steps
        self.current_step = 0
        self.phases = config.get('reward_curriculum', {
            'phase1': {'end_ratio': 0.2, 'weights': {'validity': 0.8, 'diversity': 0.2, 'hardness': 0.0}},
            'phase2': {'end_ratio': 0.5, 'weights': {'validity': 0.4, 'diversity': 0.4, 'hardness': 0.2}},
            'phase3': {'end_ratio': 1.0, 'weights': {'validity': 0.2, 'diversity': 0.2, 'hardness': 0.6}}
        })

    def step(self):
        self.current_step += 1

    def get_weights(self):
        progress = self.current_step / max(1, self.total_steps)
        
        if progress <= self.phases['phase1']['end_ratio']:
            return self.phases['phase1']['weights']
        elif progress <= self.phases['phase2']['end_ratio']:
            return self.phases['phase2']['weights']
        else:
            return self.phases['phase3']['weights']

class ToMStoryEnv(gym.Env):
    """
    RL Environment for generating ToM stories.
    
    Action Space: Discrete(15) - Different DSL actions
    State Space: Graph representation of current DSL state
    Reward: Multi-objective (hardness + diversity + validity) with Curriculum
    """
    metadata = {'render.modes': ['human']}

    def __init__(self, surrogate_model=None, config_path=None):
        super(ToMStoryEnv, self).__init__()
        
        # Calculate project root (assuming this file is in OSCT-Repo/train)
        self.project_root = Path(__file__).parent.parent
        
        # Resolve config path
        if config_path is None:
            config_path = self.project_root / "config" / "pipeline_config.yaml"
        else:
            config_path = Path(config_path)
            if not config_path.is_absolute():
                config_path = self.project_root / config_path
                
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.dsl = ExtendedToMDSL()
        self.qgen = ToMQuestionGenerator(self.dsl)
        
        # Load trained surrogate model using Singleton pattern for memory efficiency
        if surrogate_model is None:
            rel_checkpoint_path = self.config.get('paths', {}).get('surrogate_model', 'models/surrogate/all_modules.pt')
            checkpoint_path = str(self.project_root / rel_checkpoint_path)
            try:
                # Try loading on GPU first (via Singleton)
                self.surrogate = ToMInference.get_instance(checkpoint_path=checkpoint_path)
                print(f"[OK] Loaded surrogate model (Singleton) from {checkpoint_path}")
            except Exception as e:
                print(f"[WARNING] Surrogate GPU load failed: {e}. Trying CPU fallback...")
                try:
                    # Clear any failed leftovers and try on CPU
                    ToMInference.clear_instance()
                    self.surrogate = ToMInference.get_instance(checkpoint_path=checkpoint_path, device='cpu')
                    print("[OK] Loaded surrogate model on CPU")
                except Exception as e2:
                    print(f"[ERROR] Surrogate total failure: {e2}")
                    print("[WARNING] Using heuristic reward function")
                    self.surrogate = None
        else:
            self.surrogate = surrogate_model
        
        # Action space: 15 DSL actions
        self.action_space = spaces.Discrete(15)
        
        # Observation space: Graph embeddings (simplified for now)
        # Node features (128) + Edge features (64) flattened
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(256,), dtype=np.float32
        )
        
        # Max steps allowed for the agent (not strict story length)
        self.max_steps = self.config['rl_generation']['story_constraints']['max_length'] + 10
        self.current_step_count = 0
        
        # Initialize Reward Scheduler
        total_training_steps = self.config['rl_generation'].get('total_timesteps', 100000)
        self.scheduler = DynamicRewardScheduler(total_training_steps, self.config['rl_generation'])

        # Load template for variety
        import json
        rel_template_path = self.config.get('paths', {}).get('initial_template', 'data/initial_template.json')
        template_path = self.project_root / rel_template_path
        with open(template_path, 'r') as f:
            self.template_data = json.load(f)
        self.contexts = list(self.template_data['contexts'].keys())
        print(f"[OK] Loaded {len(self.contexts)} contexts from template")

    def reset(self, seed=None, options=None):
        """Reset to initial state"""
        if seed is not None:
            np.random.seed(seed)
            
        self.dsl = ExtendedToMDSL()
        self.current_step_count = 0
        
        # Randomly select a context for variety
        context_name = np.random.choice(self.contexts)
        context = self.template_data['contexts'][context_name]
        
        # Get pools from selected context
        people_pool = context['people_pool']
        rooms_pool = context['rooms_pool']
        self.objects_pool = context['objects_pool']
        self.containers_pool = context['containers_pool']
        
        # Initialize with 2-4 people from this context
        num_people = np.random.randint(2, min(5, len(people_pool) + 1))
        self.current_people = np.random.choice(people_pool, num_people, replace=False).tolist()
        
        # Place them in random rooms
        self.rooms_pool = rooms_pool
        for person in self.current_people:
            room = np.random.choice(rooms_pool)
            self.dsl.location_declaration(person, room)
            
        # Initialize objects (1-3)
        num_objects = np.random.randint(1, min(4, len(self.objects_pool) + 1))
        self.current_objects = np.random.choice(self.objects_pool, num_objects, replace=False).tolist()
        for obj in self.current_objects:
            container = np.random.choice(self.containers_pool)
            self.dsl.move_object_container("System", obj, container)
            
        # Store initial state for state representation
        self.action_history = []
        self.last_surrogate_scores = {k: 0.0 for k in ['osct_detector', 'tom_depth', 'deception', 'social_complexity', 'temporal_complexity']}
            
        return self._get_state(), {}

    def step(self, action):
        """Execute action and return (obs, reward, terminated, truncated, info)"""
        self.current_step_count += 1
        self.scheduler.step()  # Update curriculum
        self.action_history.append(action)
        
        # Execute action
        if action == 14: # STOP action
            success = True
            terminated = True
        else:
            try:
                success = self._execute_action(action)
            except Exception as e:
                success = False
            terminated = (self.current_step_count >= self.max_steps)
            
        # Get new state
        state = self._get_state()
        
        # Check if done
        terminated = (self.current_step_count >= self.max_steps)
        truncated = False  # We don't use truncation
        
        # Compute reward
        reward = self._compute_reward(success, terminated)
        
        info = {
            'valid': success,
            'story_length': len(self.dsl.story_script),
            'current_weights': self.scheduler.get_weights()
        }
        
        return state, reward, terminated, truncated, info

    def _execute_action(self, action):
        """Map action ID to DSL action"""
        try:
            if action == 0:  # enter_room
                person = np.random.choice(self.current_people)
                room = np.random.choice(self.rooms_pool)
                return self.dsl.enter_room(person, room)
                
            elif action == 1:  # leave_room
                person = np.random.choice(self.current_people)
                room = self.dsl.world_state.get(person, self.dsl.ROOM_LOCATION)
                if room:
                    return self.dsl.leave_room(person, room)
                    
            elif action == 2:  # move_object_container
                person = np.random.choice(self.current_people)
                obj = np.random.choice(self.objects_pool)
                container = np.random.choice(self.containers_pool)
                return self.dsl.move_object_container(person, obj, container)
                
            elif action == 3:  # private_communication
                p1, p2 = np.random.choice(self.current_people, 2, replace=False)
                topic = np.random.choice(["secret_plan", "hidden_truth", "fake_news"])
                return self.dsl.private_communication(p1, p2, topic)
                
            elif action == 4:  # broadcast_communication
                person = np.random.choice(self.current_people)
                topic = np.random.choice(["announcement", "warning", "rumor"])
                return self.dsl.broadcast_communication(person, topic)
                
            elif action == 5:  # lie_about_location
                liar, target = np.random.choice(self.current_people, 2, replace=False)
                obj = np.random.choice(self.objects_pool)
                false_room = np.random.choice(self.rooms_pool)
                return self.dsl.lie_about_location(liar, target, obj, false_room)
                
            elif action == 6:  # double_bluff
                if len(self.current_people) >= 3:
                    p1, p2, p3 = np.random.choice(self.current_people, 3, replace=False)
                    obj = np.random.choice(self.objects_pool)
                    loc_a, loc_b = np.random.choice(self.rooms_pool, 2, replace=False)
                    return self.dsl.double_bluff(p1, p2, p3, obj, loc_a, loc_b)
                    
            elif action == 7:  # one_way_mirror
                observer, observed = np.random.choice(self.current_people, 2, replace=False)
                obj = np.random.choice(self.objects_pool)
                desc = f"moved {obj} secretly"
                return self.dsl.one_way_mirror_observation(observer, observed, obj, desc)
                
            elif action == 8:  # fake_memory
                manipulator, target = np.random.choice(self.current_people, 2, replace=False)
                obj = np.random.choice(self.objects_pool)
                false_loc = np.random.choice(self.rooms_pool)
                return self.dsl.fake_memory_implant(manipulator, target, obj, false_loc)
                
            elif action == 14:  # END STORY
                return True # Handled in step()
                
            # Actions 9-13: Variations or no-op
            else:
                return False
                
        except Exception as e:
            return False

    def _get_state(self):
        """Convert DSL state to observation vector (256-dim)"""
        state = np.zeros(256, dtype=np.float32)
        
        # 1. Length features
        constraints = self.config['rl_generation']['story_constraints']
        story_len = len(self.dsl.story_script)
        state[0] = story_len / constraints['max_length']
        state[1] = self.current_step_count / self.max_steps
        
        # 2. Entity features
        state[2] = len(self.dsl.people) / 4.0
        state[3] = len(self.dsl.objects) / 3.0
        
        # 3. Action history (recent actions)
        recent_actions = self.action_history[-10:] if self.action_history else []
        for i, act in enumerate(recent_actions):
            if 4+i < 256:
                state[4+i] = (act + 1) / 15.0 # Normalized action ID
                
        # 4. Surrogate scores from last evaluation (if any)
        if hasattr(self, 'last_surrogate_scores'):
            state[20] = self.last_surrogate_scores.get('osct_detector', 0.0)
            state[21] = self.last_surrogate_scores.get('tom_depth', 0.0)
            state[22] = self.last_surrogate_scores.get('deception', 0.0)
            state[23] = self.last_surrogate_scores.get('social_complexity', 0.0)
            state[24] = self.last_surrogate_scores.get('temporal_complexity', 0.0)
            
        return state

    def _compute_reward(self, success, done):
        """
        Multi-objective reward with Curriculum and Shaping
        Uses trained ToM surrogate modules for evaluation
        """
        weights = self.scheduler.get_weights()
        
        # --- 1. Penalties (Negative Reward) ---
        penalty = 0.0
        
        # Existence penalty (reduced to raise reward ceiling)
        penalty -= 0.01
        
        # Invalid action penalty
        if not success:
            penalty -= 0.5
            
        # --- 2. Terminal Rewards (Only at end of story) ---
        terminal_reward = 0.0
        if done:
            # Get story text for surrogate evaluation
            story_text = "\n".join(self.dsl.story_script)
            
            # Hardness (from trained surrogate modules)
            hardness = 0.0
            if self.surrogate and len(story_text.strip()) > 0:
                try:
                    # Use all 6 trained modules for comprehensive evaluation
                    scores = self.surrogate.predict(story_text)
                    
                    # Combine module scores for hardness metric
                    self.last_surrogate_scores = scores
                    hardness = (
                        scores['osct_detector'] * 0.4 +      # Observer-Specific Complexity
                        scores['tom_depth'] * 0.3 +          # Theory of Mind depth
                        scores['deception'] * 0.15 +         # Deception complexity
                        scores['social_complexity'] * 0.075 + # Social interactions
                        scores['temporal_complexity'] * 0.075 # Temporal dynamics
                    )
                    # Normalize to [0, 1] range
                    hardness = max(0.0, min(1.0, hardness))
                    
                except Exception as e:
                    # Fallback to heuristic if surrogate fails
                    print(f"[WARNING] Surrogate evaluation failed: {e}")
                    hardness = self._heuristic_hardness()
            else:
                # Fallback heuristic when no surrogate
                hardness = self._heuristic_hardness()

            # Diversity (story length variation)
            diversity = min(len(self.dsl.story_script) / 15.0, 1.0)
            
            # Validity (Strict Constraints)
            validity = 1.0
            constraints = self.config['rl_generation']['story_constraints']
            
            # Check length constraints
            story_len = len(self.dsl.story_script)
            if story_len < constraints['min_length'] or story_len > constraints['max_length']:
                validity = 0.0
                
            # Check characters and objects
            if len(self.dsl.people) < constraints['min_people']:
                validity = 0.0
            
            # Extra penalty for very long stories to discourage dragging
            if story_len > constraints['max_length']:
                terminal_reward -= (story_len - constraints['max_length']) * 0.1
            
            # Diversity bonus: Encourage extreme scores to avoid clustering at 0.5
            diversity_bonus = 0.0
            if hardness < 0.4 or hardness > 0.7:
                diversity_bonus = 0.2  # Reward for being outside the "safe zone"
            
            # Weighted Sum (curriculum learning adjusts these weights over time)
            terminal_reward = (
                weights['hardness'] * hardness +
                weights['diversity'] * diversity +
                weights['validity'] * validity +
                diversity_bonus  # Add bonus for extreme scores
            )
            
        # Total Reward (with 1.2x scaling to overcome existence penalty)
        return penalty + (terminal_reward * 1.2)
    
    def _heuristic_hardness(self):
        """Fallback heuristic for hardness when surrogate unavailable"""
        # Surrogate should always work, return 0 if it fails
        return 0.0

    def get_story(self):
        """Return current story"""
        return self.dsl.story_script

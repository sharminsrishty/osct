"""
Extended Theory of Mind DSL with Advanced Actions
Extends ExploreTom DSL with: lie_about_location(), double_bluff(), 
one_way_mirror(), fake_memory(), and higher-order ToM tracking
"""

import copy
import sys
sys.path.append('.')
from dsl import FullBeliefTracker

class ExtendedToMDSL(FullBeliefTracker):
    """
    Extended DSL for complex Theory of Mind scenarios.
    Adds deception, false memories, one-way observations, and 4th-order beliefs.
    """
    
    def load_template(self, template_path, context_name):
        """
        Load initial state from a JSON template file.
        
        Args:
            template_path (str): Path to the initial_state_template.json file.
            context_name (str): The specific context to load (e.g., 'hospital').
        """
        import json
        
        with open(template_path, 'r') as f:
            data = json.load(f)
            
        if context_name not in data['contexts']:
            raise ValueError(f"Context '{context_name}' not found in template.")
            
        context_data = data['contexts'][context_name]
        
        # Load agents (thinking entities)
        for agent in context_data.get('agents', []):
            self.add_entity(agent['name'])
            
        # Load people pool (thinking entities)
        for person in context_data.get('people_pool', []):
            self.add_entity(person)
            
        # Load rooms
        for room in context_data.get('rooms_pool', []):
            self.rooms.add(room)
            
        # Load objects
        for obj in context_data.get('objects_pool', []):
            self.objects.add(obj)
            
        # Load containers
        for container in context_data.get('containers_pool', []):
            self.containers.add(container)
            
        return True
    
    def __init__(self):
        super().__init__()
        # Add 3rd and 4th order beliefs for deeper ToM
        self.third_order_beliefs = {}  # entity -> entity -> entity -> WorldState()
        self.fourth_order_beliefs = {}  # entity -> entity -> entity -> entity -> WorldState()
        
    def add_entity(self, entity_with_tom):
        """Override to include 3rd and 4th order beliefs (Lazy Initialization)"""
        if entity_with_tom not in self.thinking_entities:
            super().add_entity(entity_with_tom)
            
            # Initialize 3rd and 4th order beliefs containers if they don't exist
            # We do NOT pre-populate them to avoid O(N^4) memory usage
            if entity_with_tom not in self.third_order_beliefs:
                self.third_order_beliefs[entity_with_tom] = {}
            
            if entity_with_tom not in self.fourth_order_beliefs:
                self.fourth_order_beliefs[entity_with_tom] = {}
                        
            # We also don't need to update existing entities' beliefs about this new entity
            # until a specific interaction happens.

                        
    # ========== ADVANCED TOM ACTIONS ==========
    
    def lie_about_location(self, liar, target, obj, false_location, **kwargs):
        """
        Person tells another person a FALSE location for an object.
        Creates divergent beliefs (1st order ToM).
        
        Args:
            liar: Person telling the lie
            target: Person being told the lie
            obj: Object the lie is about
            false_location: The false room/container being claimed
            
        Example:
            Alex moves key to vault.
            Maya is away.
            lie_about_location("Alex", "Maya", "key", "lab")
            → Maya believes key is in lab (FALSE)
            → Alex knows Maya has false belief
        """
        # 0. Preconditions
        if liar == target:
            return False
            
        # Liar must know the true location
        true_location = self.world_state.get(obj, self.ROOM_LOCATION)
        if true_location is None:
            return False
            
        # False location must be different from true location
        if false_location == true_location:
            return False
            
        # 1. Story script update
        self.story_script.append(
            f"{liar} lied to {target}, telling them that the {obj} is in the {false_location}."
        )
        self.story_script_tuple_representation.append(
            ("lie_about_location", liar, target, obj, false_location)
        )
        
        # 2. Update beliefs - target believes the lie
        self.add_entity(liar)
        self.add_entity(target)
        self.objects.add(obj)
        
        # Target's 1st order belief: believes false location
        self.first_order_beliefs[target].update(obj, self.ROOM_LOCATION, false_location)
        
        # Liar's 2nd order belief: knows target believes false location
        self.second_order_beliefs[liar][target].update(obj, self.ROOM_LOCATION, false_location)
        
        # Liar's 1st order belief: knows true location
        self.first_order_beliefs[liar].update(obj, self.ROOM_LOCATION, true_location)
        
        return True
        
    def double_bluff(self, person1, person2, person3, obj, location_a, location_b, **kwargs):
        """
        Complex deception: Person1 lies to Person2, then Person2 lies to Person3.
        Creates 3rd order ToM (Person1 knows Person2 thinks Person3 believes X).
        
        Example:
            Key is actually in vault.
            Alex lies to Maya: "It's in the lab"
            Maya lies to Kai based on Alex's lie: "It's in the cafe" 
            → Kai believes cafe (FALSE)
            → Maya believes lab (FALSE)
            → Alex knows Maya believes lab, knows Maya told Kai cafe
        """
        # 0. Preconditions
        if len({person1, person2, person3}) != 3:
            return False
            
        true_location = self.world_state.get(obj, self.ROOM_LOCATION)
        if true_location is None:
            return False
            
        # 1. First lie: person1 → person2
        success = self.lie_about_location(person1, person2, obj, location_a)
        if not success:
            return False
            
        # 2. Second lie: person2 → person3 (based on false belief)
        self.story_script.append(
            f"{person2}, believing the key is in the {location_a}, then lied to {person3} saying it's in the {location_b}."
        )
        self.story_script_tuple_representation.append(
            ("double_bluff", person1, person2, person3, obj, location_a, location_b)
        )
        
        # Update 3rd order beliefs
        # Person3 believes location_b
        self.first_order_beliefs[person3].update(obj, self.ROOM_LOCATION, location_b)
        
        # Person2 knows Person3 believes location_b
        self.second_order_beliefs[person2][person3].update(obj, self.ROOM_LOCATION, location_b)
        
        # Person1 knows Person2 thinks Person3 believes location_b (3rd order!)
        # Person1 knows Person2 thinks Person3 believes location_b (3rd order!)
        # Lazy initialization of the belief structure
        if person1 not in self.third_order_beliefs:
            self.third_order_beliefs[person1] = {}
        if person2 not in self.third_order_beliefs[person1]:
            self.third_order_beliefs[person1][person2] = {}
        if person3 not in self.third_order_beliefs[person1][person2]:
            from dsl import WorldState
            self.third_order_beliefs[person1][person2][person3] = WorldState()
            
        self.third_order_beliefs[person1][person2][person3].update(
            obj, self.ROOM_LOCATION, location_b
        )
        
        return True
        
    def one_way_mirror_observation(self, observer, observed, obj, action_description, **kwargs):
        """
        Observer sees what Observed does, but Observed doesn't know they're being watched.
        Creates asymmetric belief update (2nd order ToM).
        
        Example:
            one_way_mirror("Maya", "Alex", "key", "moved key to vault")
            → Maya knows Alex moved key to vault
            → Alex doesn't know Maya knows
            → Maya knows Alex doesn't know she saw
        """
        # 0. Preconditions
        if observer == observed:
            return False
            
        # Both must be entities
        self.add_entity(observer)
        self.add_entity(observed)
        self.objects.add(obj)
        
        # 1. Story script
        self.story_script.append(
            f"{observer} secretly watched {observed} through a one-way mirror and saw {action_description}."
        )
        self.story_script_tuple_representation.append(
            ("one_way_mirror", observer, observed, obj, action_description)
        )
        
        # 2. Belief updates
        # Observer sees the action (update based on action_description)
        # For simplicity, assume action is about object location
        location = self.world_state.get(obj, self.ROOM_LOCATION)
        if location:
            # Observer's 1st order: knows object location
            self.first_order_beliefs[observer].update(obj, self.ROOM_LOCATION, location)
            
            # Observer's 2nd order: knows Observed knows location
            self.second_order_beliefs[observer][observed].update(obj, self.ROOM_LOCATION, location)
            
            # Observed's 1st order: knows object location (they did the action)
            self.first_order_beliefs[observed].update(obj, self.ROOM_LOCATION, location)
            
            # Observed's 2nd order: DOES NOT know Observer knows
            # (No update here - this is the key asymmetry!)
            
        return True
        
    def fake_memory_implant(self, manipulator, target, obj, false_location, **kwargs):
        """
        Manipulator makes Target believe they remember seeing obj in false_location.
        Creates false 1st order belief that Target thinks is from direct observation.
        
        Example:
            fake_memory("Alex", "Maya", "key", "rooftop")
            → Maya believes she saw key in rooftop (but she didn't)
            → Alex knows Maya has this false memory
        """
        # 0. Preconditions
        if manipulator == target:
            return False
            
        self.add_entity(manipulator)
        self.add_entity(target)
        self.objects.add(obj)
        
        # 1. Story script
        self.story_script.append(
            f"{manipulator} implanted a false memory in {target}, making them believe they saw the {obj} in the {false_location}."
        )
        self.story_script_tuple_representation.append(
            ("fake_memory", manipulator, target, obj, false_location)
        )
        
        # 2. Belief updates
        # Target believes false location with high confidence (thinks it's from memory)
        self.first_order_beliefs[target].update(obj, self.ROOM_LOCATION, false_location)
        
        # Manipulator knows target has false belief
        self.second_order_beliefs[manipulator][target].update(obj, self.ROOM_LOCATION, false_location)
        
        # Manipulator still knows true location
        true_location = self.world_state.get(obj, self.ROOM_LOCATION)
        if true_location:
            self.first_order_beliefs[manipulator].update(obj, self.ROOM_LOCATION, true_location)
            
        return True
        
    def belief_revelation(self, revealer, target, belief_subject, **kwargs):
        """
        Person reveals what they believe to another person.
        Updates 2nd order beliefs about belief transparency.
        
        Example:
            Alex believes key is in vault.
            belief_revelation("Alex", "Maya", "key_location")
            → Maya knows what Alex believes about key
        """
        # Preconditions
        if revealer == target:
            return False
            
        self.add_entity(revealer)
        self.add_entity(target)
        
        # Get revealer's belief about subject
        if belief_subject in self.objects:
            revealer_belief = self.first_order_beliefs[revealer].get(belief_subject, self.ROOM_LOCATION)
            
            if revealer_belief:
                # Story script
                self.story_script.append(
                    f"{revealer} told {target} what they believe: that the {belief_subject} is in the {revealer_belief}."
                )
                self.story_script_tuple_representation.append(
                    ("belief_revelation", revealer, target, belief_subject, revealer_belief)
                )
                
                # Target's 2nd order belief: knows what Revealer believes
                self.second_order_beliefs[target][revealer].update(
                    belief_subject, self.ROOM_LOCATION, revealer_belief
                )
                
                return True
                
        return False
        
    # ========== HELPER: Get all higher-order beliefs in textual form ==========
    
    def get_all_higher_order_beliefs_text(self):
        """Get 3rd and 4th order beliefs as text for question generation"""
        third_order_list = []
        fourth_order_list = []
        
        # 3rd order
        for e1 in self.third_order_beliefs:
            for e2 in self.third_order_beliefs[e1]:
                for e3 in self.third_order_beliefs[e1][e2]:
                    for entity, state_dict in self.third_order_beliefs[e1][e2][e3].world_state.items():
                        for location_type, v in state_dict.items():
                            if location_type == self.KNOWLEDGE:
                                for topic in v:
                                    third_order_list.append(
                                        f"{e1} believes that {e2} believes that {e3} knows about {topic}"
                                    )
                            else:
                                third_order_list.append(
                                    f"{e1} believes that {e2} believes that {e3} thinks {entity} is in {v}"
                                )
                                
        # 4th order
        for e1 in self.fourth_order_beliefs:
            for e2 in self.fourth_order_beliefs[e1]:
                for e3 in self.fourth_order_beliefs[e1][e2]:
                    for e4 in self.fourth_order_beliefs[e1][e2][e3]:
                        for entity, state_dict in self.fourth_order_beliefs[e1][e2][e3][e4].world_state.items():
                            for location_type, v in state_dict.items():
                                fourth_order_list.append(
                                    f"{e1} believes {e2} believes {e3} believes {e4} thinks {entity} is in {v}"
                                )
                                
        return third_order_list, fourth_order_list
        
    def __str__(self):
        """Extended string representation including higher-order beliefs"""
        base_str = super().__str__()
        
        third, fourth = self.get_all_higher_order_beliefs_text()
        
        if third:
            base_str += "\nThird-Order Beliefs:\n"
            for belief in third[:5]:  # Show first 5
                base_str += f"  - {belief}\n"
                
        if fourth:
            base_str += "\nFourth-Order Beliefs:\n"
            for belief in fourth[:5]:  # Show first 5
                base_str += f"  - {belief}\n"
                
        return base_str

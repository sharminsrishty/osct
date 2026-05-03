"""
Phase 3A: Bootstrap Data Generation
Hybrid generation: 50% random walks + 30% templates + 20% A* search
"""

import random
import yaml
from pathlib import Path
import json
from tqdm import tqdm
import sys
sys.path.append(str(Path(__file__).parent.parent))

from dsl_extended import ExtendedToMDSL
from question_generator import ToMQuestionGenerator
from dsl_to_graph import DSLToGraphConverter

class BootstrapGenerator:
    """Generate initial 8k stories using hybrid approach"""
    
    def __init__(self, config_path="config/pipeline_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)['bootstrap']
            
        # We no longer need hardcoded pools as we load from template
        self.template_path = "Data/initial_state_template.json"
        self.context_name = "hospital" # Default context, could be configurable
        
    def generate_all(self, output_path="data/bootstrap_stories.json"):
        """Generate all bootstrap stories"""
        num_stories = self.config['num_stories']
        
        num_random = int(num_stories * self.config['random_walk_ratio'])
        num_template = int(num_stories * self.config['template_ratio'])
        num_astar = num_stories - num_random - num_template
        
        print(f"Generating {num_stories} bootstrap stories:")
        print(f"  - Random walks: {num_random}")
        print(f"  - Template-based: {num_template}")
        print(f"  - A* search: {num_astar}")
        
        stories = []
        
        # Random walks
        for i in tqdm(range(num_random), desc="Random walks"):
            story = self.generate_random_walk()
            if story:
                stories.append(story)
                
        # Template-based
        for i in tqdm(range(num_template), desc="Template-based"):
            story = self.generate_template_based()
            if story:
                stories.append(story)
                
        # A* search
        for i in tqdm(range(num_astar), desc="A* search"):
            story = self.generate_astar()
            if story:
                stories.append(story)
                
        # Save
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(stories, f, indent=2)
            
        print(f"\nGenerated {len(stories)} stories -> {output_path}")
        return stories
        
    def generate_random_walk(self):
        """Random walk on DSL actions"""
        dsl = ExtendedToMDSL()
        
        # Load entities from template
        try:
            dsl.load_template(self.template_path, self.context_name)
        except Exception as e:
            print(f"Error loading template: {e}")
            return None
            
        # Select a subset of entities for this specific story to avoid overcrowding
        # The template has 400+ entities, we only need a few for a story
        all_people = list(dsl.people)
        all_rooms = list(dsl.rooms)
        all_objects = list(dsl.objects)
        all_containers = list(dsl.containers)
        
        if len(all_people) < 2 or len(all_rooms) < 2:
            return None
            
        # Setup entities for this story
        num_people = random.randint(2, 4)
        people = random.sample(all_people, min(num_people, len(all_people)))
        rooms = random.sample(all_rooms, min(random.randint(2, 4), len(all_rooms)))
        objects = random.sample(all_objects, min(random.randint(1, 2), len(all_objects)))
        
        # Initialize locations for selected people
        for person in people:
            room = random.choice(rooms)
            dsl.location_declaration(person, room)
            
        # Random actions
        num_actions = random.randint(self.config['min_actions'], self.config['max_actions'])
        
        actions = [
            'enter_room', 'leave_room', 'move_object_container',
            'private_communication', 'broadcast_communication'
        ]
        
        for _ in range(num_actions):
            action = random.choice(actions)
            try:
                if action == 'enter_room':
                    person = random.choice(people)
                    room = random.choice(rooms)
                    dsl.enter_room(person, room)
                    
                elif action == 'leave_room':
                    person = random.choice(people)
                    current_room = dsl.world_state.get(person, dsl.ROOM_LOCATION)
                    if current_room:
                        dsl.leave_room(person, current_room)
                        
                elif action == 'move_object_container' and objects:
                    person = random.choice(people)
                    obj = random.choice(objects)
                    container = random.choice(self.containers_pool)
                    dsl.move_object_container(person, obj, container)
                    
            except:
                pass
                
        # Generate questions
        return self._dsl_to_story_dict(dsl)
        
    def generate_template_based(self):
        """Generate from hard ToM templates"""
        dsl = ExtendedToMDSL()
        try:
            dsl.load_template(self.template_path, self.context_name)
        except:
            return None
            
        template = random.choice([
            self._template_false_belief,
            self._template_deception,
            self._template_double_bluff,
            self._template_one_way_mirror
        ])
        
        return template(dsl)
        
    def _template_false_belief(self, dsl):
        """Classic false belief scenario"""
        # Select subset from loaded dsl
        people = random.sample(list(dsl.people), 3)
        rooms = random.sample(list(dsl.rooms), 2)
        obj = random.choice(list(dsl.objects))
        all_containers = list(dsl.containers)
        container1 = random.choice(all_containers)
        container2 = random.choice([c for c in all_containers if c != container1])
        
        # Setup
        dsl.location_declaration(people[0], rooms[0])
        dsl.location_declaration(people[1], rooms[0])
        dsl.location_declaration(people[2], rooms[1])
        
        # Person 0 moves object
        dsl.move_object_container(people[0], obj, container1)
        
        # Person 1 leaves
        dsl.leave_room(people[1], rooms[0])
        
        # Person 0 moves object again
        dsl.move_object_container(people[0], obj, container2)
        
        # Person 1 returns
        dsl.enter_room(people[1], rooms[0])
        
        return self._dsl_to_story_dict(dsl)
        
    def _template_deception(self, dsl):
        """Lie about location"""
        people = random.sample(list(dsl.people), 3)
        rooms = random.sample(list(dsl.rooms), 2)
        obj = random.choice(list(dsl.objects))
        all_containers = list(dsl.containers)
        container_real = random.choice(all_containers)
        container_lie = random.choice([c for c in all_containers if c != container_real])
        
        dsl.location_declaration(people[0], rooms[0])
        dsl.location_declaration(people[1], rooms[1])
        dsl.location_declaration(people[2], rooms[0])
        
        # Person 0 moves object
        dsl.move_object_container(people[0], obj, container_real)
        
        # Person 0 lies to person 1
        dsl.lie_about_location(people[0], people[1], obj, container_lie)
        
        return self._dsl_to_story_dict(dsl)
        
    def _template_double_bluff(self, dsl):
        """Nested deception"""
        people = random.sample(list(dsl.people), 4)
        rooms = random.sample(list(dsl.rooms), 2)
        obj = random.choice(list(dsl.objects))
        
        dsl.location_declaration(people[0], rooms[0])
        dsl.location_declaration(people[1], rooms[1])
        dsl.location_declaration(people[2], rooms[1])
        dsl.location_declaration(people[3], rooms[0])
        
        dsl.move_object_container(people[0], obj, random.choice(list(dsl.containers)))
        dsl.double_bluff(people[0], people[1], people[2], obj, rooms[0], rooms[1])
        
        return self._dsl_to_story_dict(dsl)
        
    def _template_one_way_mirror(self, dsl):
        """Asymmetric observation"""
        people = random.sample(list(dsl.people), 3)
        rooms = random.sample(list(dsl.rooms), 2)
        obj = random.choice(list(dsl.objects))
        container = random.choice(list(dsl.containers))
        
        dsl.location_declaration(people[0], rooms[0])
        dsl.location_declaration(people[1], rooms[1])
        dsl.location_declaration(people[2], rooms[0])
        
        dsl.move_object_container(people[0], obj, container)
        dsl.one_way_mirror_observation(people[1], people[0], obj, f"moved {obj} to {container}")
        
        return self._dsl_to_story_dict(dsl)
        
    def generate_astar(self):
        """A* guided search for complex belief states"""
        dsl = ExtendedToMDSL()
        try:
            dsl.load_template(self.template_path, self.context_name)
        except:
            return None
            
        # Setup
        people = random.sample(list(dsl.people), 4)
        rooms = random.sample(list(dsl.rooms), 3)
        obj = random.choice(list(dsl.objects))
        
        for person in people:
            dsl.location_declaration(person, random.choice(rooms))
            
        # A* heuristic: maximize belief complexity
        best_complexity = 0
        best_dsl = None
        
        for _ in range(10):  # Try 10 action sequences
            test_dsl = self._copy_dsl_state(dsl)
            
            # Try random action sequence
            for _ in range(random.randint(5, 10)):
                action = random.choice(['move', 'lie', 'enter', 'leave'])
                try:
                    if action == 'move':
                        person = random.choice(people)
                        test_dsl.move_object_container(person, obj, random.choice(list(test_dsl.containers)))
                    elif action == 'lie':
                        liar, target = random.sample(people, 2)
                        test_dsl.lie_about_location(liar, target, obj, random.choice(rooms))
                    elif action == 'enter':
                        test_dsl.enter_room(random.choice(people), random.choice(rooms))
                    elif action == 'leave':
                        person = random.choice(people)
                        room = test_dsl.world_state.get(person, test_dsl.ROOM_LOCATION)
                        if room:
                            test_dsl.leave_room(person, room)
                except:
                    pass
                    
            # Evaluate complexity
            complexity = self._compute_belief_complexity(test_dsl)
            if complexity > best_complexity:
                best_complexity = complexity
                best_dsl = test_dsl
                
        return self._dsl_to_story_dict(best_dsl) if best_dsl else self.generate_random_walk()
        
    def _compute_belief_complexity(self, dsl):
        """Heuristic for A*: count belief conflicts and orders"""
        complexity = 0
        
        # Count false beliefs
        for person in dsl.people:
            for obj in dsl.objects:
                belief = dsl.first_order_beliefs[person].get(obj, dsl.ROOM_LOCATION)
                truth = dsl.world_state.get(obj, dsl.ROOM_LOCATION)
                if belief and truth and belief != truth:
                    complexity += 2
                    
        # Count 2nd order beliefs
        for p1 in dsl.people:
            for p2 in dsl.people:
                if p1 != p2 and p2 in dsl.second_order_beliefs.get(p1, {}):
                    complexity += 1
                    
        # Story length bonus
        complexity += len(dsl.story_script) * 0.5
        
        return complexity
        
    def _copy_dsl_state(self, dsl):
        """Deep copy DSL state"""
        import copy
        return copy.deepcopy(dsl)
        
    def _dsl_to_story_dict(self, dsl):
        """Convert DSL to story dictionary"""
        qgen = ToMQuestionGenerator(dsl)
        questions = qgen.generate_all_questions(max_per_type=self.config['questions_per_story'])
        
        converter = DSLToGraphConverter()
        graph = converter.convert(dsl)
        features = converter.extract_hardness_features(dsl, graph)
        
        return {
            "story": " ".join(dsl.story_script),
            "story_script": dsl.story_script,
            "questions": [
                {"question": q, "answer": a, "tom_order": order}
                for q, a, order in questions
            ],
            "num_questions": len(questions),
            "hardness_features": features,
            "graph_data": {
                "num_nodes": graph['num_nodes'],
                "num_edges": graph['num_edges']
            }
        }


if __name__ == "__main__":
    generator = BootstrapGenerator()
    stories = generator.generate_all()
    print(f"\n✅ Bootstrap generation complete: {len(stories)} stories")

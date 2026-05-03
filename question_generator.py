"""
Question Generator for Theory of Mind Stories
Generates 1st through 4th order ToM questions automatically from DSL state
"""

import random
from typing import List, Tuple, Dict
from dsl_extended import ExtendedToMDSL

class ToMQuestionGenerator:
    """
    Automatically generates ToM questions from DSL state.
    Supports 1st-4th order ToM, memory questions, and emotion inference.
    """
    
    def __init__(self, dsl_state: ExtendedToMDSL):
        self.dsl = dsl_state
        
    def generate_all_questions(self, max_per_type=3) -> List[Tuple[str, str, int]]:
        """
        Generate diverse ToM questions from current DSL state.
        
        Returns:
            List of (question, answer, tom_order) tuples
        """
        questions = []
        
        # 1st order ToM
        questions.extend(self.generate_first_order_questions(max_per_type))
        
        # 2nd order ToM
        questions.extend(self.generate_second_order_questions(max_per_type))
        
        # 3rd order ToM
        questions.extend(self.generate_third_order_questions(max_per_type))
        
        # 4th order ToM
        questions.extend(self.generate_fourth_order_questions(max_per_type))
        
        # Memory questions
        questions.extend(self.generate_memory_questions(max_per_type))
        
        # Emotion inference
        questions.extend(self.generate_emotion_questions(max_per_type))
        
        return questions
        
    def generate_first_order_questions(self, max_count=3) -> List[Tuple[str, str, int]]:
        """
        1st order: "Where does Person X think the object is?"
        """
        questions = []
        
        for person in self.dsl.people:
            for obj in self.dsl.objects:
                belief = self.dsl.first_order_beliefs[person].get(obj, self.dsl.ROOM_LOCATION)
                if belief and not str(belief).startswith("not("):
                    question = f"Where does {person} think the {obj} is?"
                    answer = str(belief)
                    questions.append((question, answer, 1))
                    
                    if len(questions) >= max_count:
                        return questions
                        
        return questions[:max_count]
        
    def generate_second_order_questions(self, max_count=3) -> List[Tuple[str, str, int]]:
        """
        2nd order: "Where does Person X think Person Y believes the object is?"
        """
        questions = []
        
        for person1 in self.dsl.people:
            for person2 in self.dsl.people:
                if person1 == person2:
                    continue
                    
                if person2 not in self.dsl.second_order_beliefs.get(person1, {}):
                    continue
                    
                for obj in self.dsl.objects:
                    belief = self.dsl.second_order_beliefs[person1][person2].get(
                        obj, self.dsl.ROOM_LOCATION
                    )
                    if belief and not str(belief).startswith("not("):
                        question = f"Where does {person1} think {person2} believes the {obj} is?"
                        answer = str(belief)
                        questions.append((question, answer, 2))
                        
                        if len(questions) >= max_count:
                            return questions
                            
        return questions[:max_count]
        
    def generate_third_order_questions(self, max_count=3) -> List[Tuple[str, str, int]]:
        """
        3rd order: "Where does X think Y believes Z thinks the object is?"
        """
        questions = []
        
        for p1 in self.dsl.people:
            if p1 not in self.dsl.third_order_beliefs:
                continue
                
            for p2 in self.dsl.people:
                if p2 not in self.dsl.third_order_beliefs[p1]:
                    continue
                    
                for p3 in self.dsl.people:
                    if p3 not in self.dsl.third_order_beliefs[p1][p2]:
                        continue
                        
                    if p1 == p2 or p2 == p3 or p1 == p3:
                        continue
                        
                    for obj in self.dsl.objects:
                        belief = self.dsl.third_order_beliefs[p1][p2][p3].get(
                            obj, self.dsl.ROOM_LOCATION
                        )
                        if belief and not str(belief).startswith("not("):
                            question = f"Where does {p1} think {p2} believes {p3} thinks the {obj} is?"
                            answer = str(belief)
                            questions.append((question, answer, 3))
                            
                            if len(questions) >= max_count:
                                return questions
                                
        return questions[:max_count]
        
    def generate_fourth_order_questions(self, max_count=3) -> List[Tuple[str, str, int]]:
        """
        4th order: "Where does W think X believes Y thinks Z believes the object is?"
        """
        questions = []
        
        for p1 in self.dsl.people:
            if p1 not in self.dsl.fourth_order_beliefs:
                continue
                
            for p2 in self.dsl.fourth_order_beliefs[p1]:
                for p3 in self.dsl.fourth_order_beliefs[p1][p2]:
                    for p4 in self.dsl.fourth_order_beliefs[p1][p2][p3]:
                        if len({p1, p2, p3, p4}) != 4:
                            continue
                            
                        for obj in self.dsl.objects:
                            belief = self.dsl.fourth_order_beliefs[p1][p2][p3][p4].get(
                                obj, self.dsl.ROOM_LOCATION
                            )
                            if belief and not str(belief).startswith("not("):
                                question = f"Where does {p1} think {p2} believes {p3} thinks {p4} believes the {obj} is?"
                                answer = str(belief)
                                questions.append((question, answer, 4))
                                
                                if len(questions) >= max_count:
                                    return questions
                                    
        return questions[:max_count]
        
    def generate_memory_questions(self, max_count=2) -> List[Tuple[str, str, int]]:
        """
        Memory: "Who was in the room when X moved the object?"
        """
        questions = []
        
        # Parse story for witness tracking
        for action_tuple in self.dsl.story_script_tuple_representation:
            if action_tuple[0] == "move_object_container":
                action, person, obj, container = action_tuple[:4]
                
                # Find who was in the room
                room = self.dsl.world_state.get(obj, self.dsl.ROOM_LOCATION)
                witnesses = [
                    p for p in self.dsl.people
                    if self.dsl.first_order_beliefs[p].get(obj, self.dsl.CONTAINER_LOCATION) == container
                ]
                
                if witnesses:
                    question = f"Who knew that {person} moved the {obj} to the {container}?"
                    answer = ", ".join(sorted(witnesses))
                    questions.append((question, answer, 1))
                    
                    if len(questions) >= max_count:
                        return questions
                        
        return questions[:max_count]
        
    def generate_emotion_questions(self, max_count=2) -> List[Tuple[str, str, int]]:
        """
        Emotion: "How would X feel if they found out Y lied to them?"
        """
        questions = []
        
        # Look for lies in story
        for action_tuple in self.dsl.story_script_tuple_representation:
            if action_tuple[0] == "lie_about_location":
                action, liar, target, obj, false_loc = action_tuple
                
                question = f"How would {target} feel if they discovered {liar} lied about the {obj}'s location?"
                answer = "deceived"  # or "betrayed", "upset"
                questions.append((question, answer, 2))
                
                if len(questions) >= max_count:
                    return questions
                    
        return questions[:max_count]
        
    def get_hardness_features(self, question: str, answer: str, tom_order: int) -> Dict:
        """
        Extract features that predict question hardness for BeliefGNN.
        
        Returns:
            Dictionary with hardness features
        """
        return {
            "tom_order": tom_order,
            "num_entities": len(self.dsl.people),
            "num_objects": len(self.dsl.objects),
            "story_length": len(self.dsl.story_script),
            "has_deception": any(
                action[0] in ["lie_about_location", "double_bluff", "fake_memory"]
                for action in self.dsl.story_script_tuple_representation
            ),
            "has_asymmetric_knowledge": any(
                action[0] == "one_way_mirror"
                for action in self.dsl.story_script_tuple_representation
            ),
            "belief_conflicts": self._count_belief_conflicts(),
        }
        
    def _count_belief_conflicts(self) -> int:
        """Count how many people have conflicting beliefs about object locations"""
        conflicts = 0
        
        for obj in self.dsl.objects:
            beliefs = {}
            for person in self.dsl.people:
                belief = self.dsl.first_order_beliefs[person].get(obj, self.dsl.ROOM_LOCATION)
                if belief and not str(belief).startswith("not("):
                    beliefs[person] = belief
                    
            # If >1 unique belief, there's conflict
            if len(set(beliefs.values())) > 1:
                conflicts += 1
                
        return conflicts

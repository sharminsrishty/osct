import copy
import collections


class WorldState:
    def __init__(self):
        self.world_state = {}  # [entity/thing -> properties]

    def __str__(self):
        return str(self.world_state)

    def update(self, entity, property_name, new_property_value, replaces_previous=True):
        if entity not in self.world_state:
            self.world_state[entity] = {}
        if property_name not in self.world_state[entity]:
            self.world_state[entity][property_name] = set(
                []
            )  # assuming property might not replace previous

        if replaces_previous:
            old_property_value = self.world_state[entity][property_name]
            self.world_state[entity][property_name] = new_property_value
            return old_property_value != new_property_value
        else:
            old_property_value = copy.copy(self.world_state[entity][property_name])
            self.world_state[entity][property_name].add(new_property_value)
            return new_property_value not in old_property_value

    def get(self, entity, property_name):
        return self.world_state.get(entity, {}).get(property_name, None)

    def get_all_properties(self, entity):
        return self.world_state.get(entity, {})

    def keys(self):
        return self.world_state.keys()
    
    
class FullBeliefTracker:
    """
    Domain-Specific language for Theory of Mind reasoning.

    All actions return a boolean that represents whether the action was successfully performed ot not.
    All actions have the same three-step structure (sometimes in different order):
        0. Checking the preconditions to execute the action (e.g. we cannot move an object if it is already there)
        1. Update the story script and update object variables (e.g. self.objects)
        2. Update the world state and the beliefs of all action witnesses

    Preconditions need to be checked before any world state or belief update, as there is no way to roll back an update.

    Communication can be about abstract topics (knowledge) or about to communicate something about
    the current world state. This has to be knowledge that the speaker already possesses and needs to match
    the ground truth to simplify and avoid considerations about e.g. outdated information.
    """

    CONTAINER_LOCATION = "container_location"
    ROOM_LOCATION = "room_location"
    KNOWLEDGE = "<knowledge>"
    GENERAL_STATE_UPDATE = "<state_update>"
    PROPERTIES_TEXTUAL_TRANSLATION = {
        ROOM_LOCATION: "{} is in the {}",
        CONTAINER_LOCATION: "{} is in the {}",
        KNOWLEDGE: "the {}",
    }

    def __init__(self):
        self.thinking_entities = set([])  # entities with thought
        self.world_state = WorldState()  # [entity/thing -> properties]

        # super simple implementation, we could consider higher levels of recursion
        self.first_order_beliefs = {}  # entity -> WorldState()
        self.second_order_beliefs = {}  # entity -> entity -> WorldState()

        self.story_script = []
        self.story_script_tuple_representation = []

        self.people = set([])
        self.containers = set([])
        self.objects = set([])
        self.topics = set([])
        self.rooms = set([])

        self.visible_property_names = set([self.ROOM_LOCATION])
        self.invisible_property_names = set([self.CONTAINER_LOCATION, self.KNOWLEDGE])

    def __str__(self):
        object_str = ""
        object_str += "Story: " + " ".join(self.story_script) + "\n"
        object_str += f"WorldState: {self.world_state.__str__()}\n"
        for e in self.first_order_beliefs:
            object_str += (
                f"\tFirstOrder[{e}]: {self.first_order_beliefs[e].__str__()}\n"
            )
        for e in self.second_order_beliefs:
            for e2 in self.second_order_beliefs[e]:
                object_str += f"\t\tSecondOrder[{e}][{e2}]: {self.second_order_beliefs[e][e2].__str__()}\n"
        return object_str

    def add_entity(self, entity_with_tom):
        if entity_with_tom not in self.thinking_entities:
            self.thinking_entities.add(entity_with_tom)
            self.first_order_beliefs[entity_with_tom] = WorldState()
            self.second_order_beliefs[entity_with_tom] = {
                e: WorldState() for e in self.thinking_entities
            }
            for e in self.thinking_entities:
                self.second_order_beliefs[e][entity_with_tom] = WorldState()
            self.people.add(entity_with_tom)

    def is_object_visible(self, world_state, obj):
        # Simplification: the only way to be hidden in our world modeling is to be inside a container
        return world_state.get(obj, self.CONTAINER_LOCATION) is None

    def is_property_visible(self, property_name):
        return property_name in self.visible_property_names

    def add_property(self, property_name, is_visible):
        if is_visible:
            self.visible_property_names.add(property_name)
        else:
            self.invisible_property_names.add(property_name)
        assert (
            len(self.visible_property_names & self.invisible_property_names) == 0
        ), "There should not be overlap between visible and invisible properties"

    # **************** UTILS FOR TURNING STUFF INTO TEXT ****************
    def _enumeration_in_text(self, people_list):
        if len(people_list) == 1:
            return people_list[0]
        if len(people_list) == 2:
            return f"{people_list[0]} and {people_list[1]}"
        return f"{', '.join(people_list[:-1])}, and {people_list[-1]}"

    def _textifying_communication_topic(self, topic):
        if isinstance(topic, str):
            return topic
        if isinstance(topic, tuple):
            entity, property_name, new_property_value, replaces_previous = topic
            if (
                property_name == self.ROOM_LOCATION
                or property_name == self.CONTAINER_LOCATION
            ):
                if entity in self.people:
                    return f"{entity} is in the {new_property_value}"  # names do not start with 'the'
                else:
                    return f"the {entity} is in the {new_property_value}"
        assert False, "Unimplemented textification"

    def get_all_beliefs_in_textual_form(self):
        # A. world state beliefs (does not include knowledge since it is only mental)
        prev_world_state_list = []
        for entity, state_dict in self.world_state.world_state.items():
            for location_type, v in state_dict.items():
                if location_type.startswith(f"{self.GENERAL_STATE_UPDATE} "):
                    self.PROPERTIES_TEXTUAL_TRANSLATION[location_type] = "{} {}"
                prev_world_state_list.append(
                    self.PROPERTIES_TEXTUAL_TRANSLATION[location_type].format(entity, v)
                )

        # B. First order beliefs
        prev_first_order_beliefs_list = []
        for entity, state_dict in self.first_order_beliefs.items():
            for entity2, state_dict2 in state_dict.world_state.items():
                if entity == entity2:
                    continue
                for location_type, v in state_dict2.items():
                    if location_type == self.KNOWLEDGE:
                        for e in v:
                            prev_first_order_beliefs_list.append(
                                f"{entity} heard about "
                                + self.PROPERTIES_TEXTUAL_TRANSLATION[
                                    location_type
                                ].format(e)
                            )
                    else:
                        prev_first_order_beliefs_list.append(
                            f"{entity} believes that "
                            + self.PROPERTIES_TEXTUAL_TRANSLATION[location_type].format(
                                entity2, v
                            )
                        )

        # C. Second order beliefs
        prev_second_order_beliefs_list = []
        for entity, state_dict in self.second_order_beliefs.items():
            for entity1, state_dict1 in state_dict.items():
                if entity == entity1:
                    continue
                for entity2, state_dict2 in state_dict1.world_state.items():
                    for location_type, v in state_dict2.items():
                        if location_type == self.KNOWLEDGE:
                            for e in v:
                                prev_second_order_beliefs_list.append(
                                    f"{entity} believes that {entity1} heard about "
                                    + self.PROPERTIES_TEXTUAL_TRANSLATION[
                                        location_type
                                    ].format(e)
                                )
                        else:
                            prev_second_order_beliefs_list.append(
                                f"{entity} believes that {entity1} believes that "
                                + self.PROPERTIES_TEXTUAL_TRANSLATION[
                                    location_type
                                ].format(entity2, v)
                            )

        return (
            prev_world_state_list,
            prev_first_order_beliefs_list,
            prev_second_order_beliefs_list,
        )

    # **************** UTILS FOR PEEKING AND DISTRACTED ****************
    def _add_peeking_and_distracted_story_script_and_tuple_representation(
        self, **kwargs
    ):
        if kwargs.get("people_peeking") or kwargs.get("people_distracted"):
            text = "While this action was happening, "
            if kwargs.get("people_peeking"):
                text += f"{self._enumeration_in_text(kwargs.get('people_peeking'))} witnessed this action in secret (and only this action)."
            if kwargs.get("people_peeking") and kwargs.get("people_distracted"):
                text = text[:-1]
                text += "; also, "
            if kwargs.get("people_distracted"):
                text += f"{self._enumeration_in_text(kwargs.get('people_distracted'))} got distracted and did not realize what happened, without anyone noticing the brief lack of attention, and going back to paying attention immediately after the action was finished."
            self.story_script.append(text)
            self.story_script_tuple_representation.append(
                (
                    "peeking_distracted",
                    kwargs.get("people_peeking", []),
                    kwargs.get("people_distracted", []),
                )
            )

    def _check_basic_peeking_and_distracted_preconditions(
        self, witnesses, person_performing_action=None, **kwargs
    ):
        """
        - if there is a person performing the action, they cannot be peeking
        - if there is a person performing the action, they cannot be distracted
        - the peeker should not be a witness otherwise
        - the distracted should be witnesses if they were paying attention
        - no one can be distracted and peeking at the same time

        Some of these checks may be redundant if person_performing_action is already included in witnesses.
        """
        if (
            person_performing_action is not None
            and person_performing_action in kwargs.get("people_peeking", [])
        ):  # the person_performing_action cannot be peeking
            return False
        if (
            person_performing_action is not None
            and person_performing_action in kwargs.get("people_distracted", [])
        ):  # the person_performing_action cannot be distracted
            return False
        if any(
            p in witnesses for p in kwargs.get("people_peeking", [])
        ):  # the peeker should not be a witness otherwise
            return False
        if any(
            p not in witnesses for p in kwargs.get("people_distracted", [])
        ):  # the distracted should be witnesses if they were paying attention
            return False
        if (
            len(
                set(kwargs.get("people_peeking", []))
                & set(kwargs.get("people_distracted", []))
            )
            > 0
        ):  # no one can be distracted and peeking at the same time
            return False
        for p in kwargs.get("people_peeking", []):
            self.add_entity(p)
        return True

    def _real_witnesses_after_peeking_and_distracted(self, witnesses, **kwargs):
        return set(witnesses + kwargs.get("people_peeking", [])) - set(
            kwargs.get("people_distracted", [])
        )

    # ************************** ACTIONS ********************************
    def location_declaration(self, entity, room, is_thinking_entity=True):
        enter_success = self.enter_room(
            entity,
            room,
            skip_story_script_update=True,
            is_thinking_entity=is_thinking_entity,
        )
        if enter_success:
            self.story_script.append(f"{entity} is in the {room}.")
            self.story_script_tuple_representation.append(
                ("location_declaration", entity, room)
            )
        return enter_success

    def enter_room(
        self,
        entity,
        room,
        skip_story_script_update=False,
        is_thinking_entity=True,
        **kwargs,
    ):
        """
        A person/object enters the room.

        This can be used as a standalone action ("John enters the room") or as a helper in other functions.
        Enter room is the most complicated of belief updates, since when people reenter a room, they subtly gain the information of the new location they enter.

        Args:
            skip_story_script_update (bool): determines whether to update the story script or not (useful when calling this as a helper function).
            is_thinking_entity (bool): determines if the entity entering the room should have its own belief entries in self.first_order_beliefs or not (useful when calling this as a helper function).
        """
        assert (
            is_thinking_entity or skip_story_script_update
        ), "is_thinking_entity=False => skip_story_script_update=True, since objects cannot magically enter a room."

        # 0. Preconditions
        ## 0.a Preconditions about the person & object locations
        if self.world_state.get(entity, self.ROOM_LOCATION) == room:
            return False

        ## 0.b Preconditions about peeking & distracted people (needs to be checked before any world state update)
        witnesses = [
            W
            for W in self.thinking_entities
            if self.world_state.get(W, self.ROOM_LOCATION) == room
        ]  # does not include person yet
        successful_checks = self._check_basic_peeking_and_distracted_preconditions(
            witnesses, entity, **kwargs
        )
        if not successful_checks:
            return False

        # 2. Update world state & beliefs of all witnesses
        ## 2.a Update explicit knowledge gain: the witnesses see the new person coming into the room
        if is_thinking_entity:
            self.add_entity(entity)
        self.rooms.add(room)
        self.world_state.update(entity, self.ROOM_LOCATION, room)
        witnesses = [
            W
            for W in self.thinking_entities
            if self.world_state.get(W, self.ROOM_LOCATION) == room
        ]  # includes person that entered
        for w in self._real_witnesses_after_peeking_and_distracted(witnesses, **kwargs):
            self.first_order_beliefs[w].update(entity, self.ROOM_LOCATION, room)
            for b in witnesses:
                self.second_order_beliefs[w][b].update(entity, self.ROOM_LOCATION, room)

        ## 2.b Implicit knowledge gain that person entering the room and the witnesses gain as a result of the action
        ## (When someone enters a room, they observe what's in the room and what's changed; the witnesses know this)
        ## (It's crucial to distinguish whether the object, and particular properties of an object, are visible or not)
        objects_and_people_in_room = [
            W
            for W in self.world_state.keys()
            if self.world_state.get(W, self.ROOM_LOCATION) == room
        ]
        entity_is_actually_a_person = entity in self.first_order_beliefs
        for e in objects_and_people_in_room:
            is_e_visible = self.is_object_visible(self.world_state, e)
            e_used_to_be_visible_to_person = (
                entity_is_actually_a_person
                and self.is_object_visible(self.first_order_beliefs[entity], e)
            )
            e_is_known_to_person = (
                entity_is_actually_a_person
                and len(self.first_order_beliefs[entity].get_all_properties(e)) > 0
            )

            ### 2.b.1 Knowledge update if an object is not visible
            # The only relevant case is when someone reenters a room and they do not see an object/people they used to see
            # If they didn't use to be able to see the entity (e.g. it was already inside of a container), then they'll assume object permanence and no changes are needed.
            # If they used to be able, knowledge is updated to 'not(???)' to trigger the "not(" detectors.
            if (
                not is_e_visible
                and entity_is_actually_a_person
                and e_used_to_be_visible_to_person
                and e_is_known_to_person
            ):
                self.first_order_beliefs[entity].update(
                    e, self.ROOM_LOCATION, "not(???)"
                )
                # current witnesses know that the person coming back does not know where the object is
                for w in self._real_witnesses_after_peeking_and_distracted(
                    witnesses, **kwargs
                ):
                    self.second_order_beliefs[w][entity].update(
                        e, self.ROOM_LOCATION, "not(???)"
                    )
                for w in witnesses:
                    self.second_order_beliefs[entity][w].update(
                        e, self.ROOM_LOCATION, "not(???)"
                    )

            ### 2.b.2 Knowledge update if an object is visible. Only concerns visible properties of the visible object.
            if is_e_visible:
                visible_properties_of_e = [
                    (prop_type, self.world_state.get(e, prop_type))
                    for prop_type in self.world_state.get_all_properties(e).keys()
                    if self.is_property_visible(prop_type)
                ]

                ### A person reenters the room and sees the visible properties of visible objects
                ### We assume perfect vision for simplicity.
                if entity_is_actually_a_person:
                    for property_name, property_value in visible_properties_of_e:
                        self.first_order_beliefs[entity].update(
                            e, property_name, property_value
                        )

                ### A person reenters the room, and everyone in the room knows that everyone else in the room knows
                ### about the visible properties of an object. Updating here since "witnesses" contains the new person.
                ### One of those visible properties is the object's location, so no special code is needed!
                ### We assume perfect vision for simplicity.
                for w in self._real_witnesses_after_peeking_and_distracted(
                    witnesses, **kwargs
                ):
                    for b in witnesses:
                        for property_name, property_value in visible_properties_of_e:
                            self.second_order_beliefs[w][b].update(
                                e, property_name, property_value
                            )

        # 1. Story script update & story script tuple representation update & update objects/containers/rooms
        if not skip_story_script_update:
            self.story_script.append(f"{entity} entered the {room}.")
            self.story_script_tuple_representation.append(("enter_room", entity, room))
        self._add_peeking_and_distracted_story_script_and_tuple_representation(**kwargs)
        return True

    def _leave_location(
        self,
        entity,
        location,
        skip_story_script_update=False,
        location_type=ROOM_LOCATION,
        **kwargs,
    ):
        """
        An entity (person/object) leaves a location (room/container).
        """

        # 0. Check preconditions
        ## 0.a Preconditions about the person & object locations
        # MSCLARNOTES: removed redundant checks
        if (
            self.world_state.get(entity, location_type) != location
        ):  # Person must not already be in the desired destination location
            return False

        ## X. Witness computation. Even if the update is about a container, witnesses are those in the room.
        # Done here since this affects preconditions about peeking & distracted people
        room_location_entity = self.world_state.get(entity, self.ROOM_LOCATION)
        witnesses = [
            W
            for W in self.thinking_entities
            if self.world_state.get(W, self.ROOM_LOCATION) == room_location_entity
        ]  # includes "entity" on purpose

        ## 0.b Preconditions about peeking & distracted people
        successful_checks = self._check_basic_peeking_and_distracted_preconditions(
            witnesses, entity, **kwargs
        )
        if not successful_checks:
            return False

        # 2. Update world state & beliefs of all witnesses
        not_location_str = f"not({location})"
        self.world_state.update(entity, location_type, not_location_str)
        for w in self._real_witnesses_after_peeking_and_distracted(witnesses, **kwargs):
            self.first_order_beliefs[w].update(entity, location_type, not_location_str)
            for b in witnesses:
                self.second_order_beliefs[w][b].update(
                    entity, location_type, not_location_str
                )

        # 1. Story script update & story script tuple representation update & update objects/containers/rooms
        if not skip_story_script_update:
            self.story_script.append(f"{entity} left the {location}.")
            self.story_script_tuple_representation.append(
                ("leave_room", entity, location)
            )
            self._add_peeking_and_distracted_story_script_and_tuple_representation(
                **kwargs
            )
        return True

    def leave_room(self, entity, location, skip_story_script_update=False, **kwargs):
        return self._leave_location(
            entity, location, skip_story_script_update, self.ROOM_LOCATION, **kwargs
        )

    def leave_container(
        self, entity, location, skip_story_script_update=False, **kwargs
    ):
        return self._leave_location(
            entity,
            location,
            skip_story_script_update,
            self.CONTAINER_LOCATION,
            **kwargs,
        )

    def move_object_container(self, person, obj, container, **kwargs):
        """
        Moving an object to a container.

        We detect the room in which the object is, and assume that everyone in that room can see it being moved.

        Preconditions:
            - The person and the object are initially in the same room
            - The room needs to be an actual location (not "not(kitchen)")
            - The destination room of the object cannot be the current room
        """

        # 0. Check preconditions
        ## 0.a Preconditions about the person & object locations
        room1 = self.world_state.get(obj, self.ROOM_LOCATION)
        room2 = self.world_state.get(person, self.ROOM_LOCATION)
        if (
            room2 is None
        ):  # not enforcing this can be problematic when this sentence is in the middle of a story
            return False
        if room1 is not None and room1 != room2:  # contradicting locations
            return False
        room = room2
        if room.startswith("not("):
            return False
        if container == self.world_state.get(
            obj, self.CONTAINER_LOCATION
        ):  # you cannot move the object if it is already there
            return False

        ## 0.b Preconditions about peeking & distracted people
        witnesses = [
            W
            for W in self.thinking_entities
            if self.world_state.get(W, self.ROOM_LOCATION) == room
        ]  # includes person
        successful_checks = self._check_basic_peeking_and_distracted_preconditions(
            witnesses, person, **kwargs
        )
        if not successful_checks:
            return False

        # 1. Story script update & story script tuple representation update & update objects/containers/rooms
        self.story_script.append(
            f"{person} moved the {obj} to the {container}, which is also located in the {room}."
        )
        self.story_script_tuple_representation.append(
            ("move_object_container", person, obj, container)
        )
        self._add_peeking_and_distracted_story_script_and_tuple_representation(**kwargs)
        self.objects.add(obj)
        self.containers.add(container)
        self.rooms.add(room)

        # 2. Update world state & beliefs of all witnesses
        self.world_state.update(obj, self.CONTAINER_LOCATION, container)
        self.world_state.update(obj, self.ROOM_LOCATION, room)
        self.world_state.update(container, self.ROOM_LOCATION, room)
        for w in self._real_witnesses_after_peeking_and_distracted(witnesses, **kwargs):
            self.first_order_beliefs[w].update(obj, self.CONTAINER_LOCATION, container)
            self.first_order_beliefs[w].update(obj, self.ROOM_LOCATION, room)
            for b in witnesses:
                self.second_order_beliefs[w][b].update(
                    obj, self.CONTAINER_LOCATION, container
                )
                self.second_order_beliefs[w][b].update(obj, self.ROOM_LOCATION, room)
        for b in witnesses:
            for w in witnesses:
                self.second_order_beliefs[b][w].update(
                    obj, self.CONTAINER_LOCATION, container
                )
                self.second_order_beliefs[b][w].update(obj, self.ROOM_LOCATION, room)
        return True

    def move_object_room(
        self, person, obj, new_room, object_leaves_container_behind=True
    ):
        """
        Moving an object to a room.

        We detect the room in which the object is, and assume that everyone in that room can see it being moved.

        Preconditions:
            - The person and the object are initially in the same room
            - The room needs to be an actual location (not "not(kitchen)")
            - The destination room of the object cannot be the current room

        Notes:
            - Moving an object to a new room does not currently support peeking & distracted,
                since we'd need to distinguish if they were peeking in the source or target room.
            - We only tested object_leaves_container_behind=True.
        """

        # 0. Check preconditions
        room1 = self.world_state.get(obj, self.ROOM_LOCATION)
        room2 = self.world_state.get(person, self.ROOM_LOCATION)
        if (
            room1 is None or room2 is None
        ):  # both locations need to have been mentioned for easier understanding
            return False
        if room1 != room2:  # contradicting locations
            return False
        room = room1
        if room.startswith("not("):
            return False
        if room == new_room:  # you cannot move the object if it is already there
            return False

        # 1. Story script update & story script tuple representation update & update objects/containers/rooms
        container = self.world_state.get(obj, self.CONTAINER_LOCATION)
        container = (
            None if container is None or container.startswith("not(") else container
        )
        if container is not None and object_leaves_container_behind:
            self.story_script.append(
                f"{person} moved the {obj} to the {new_room}, leaving the {container} in its original location."
            )
        elif container is not None and not object_leaves_container_behind:
            assert (
                False
            ), "We did not test this variant, although it should be simple to do so."
            self.story_script.append(
                f"{person} moved the {obj} to the {new_room}, still inside {container}."
            )
        else:
            self.story_script.append(f"{person} moved the {obj} to the {new_room}.")
        self.story_script_tuple_representation.append(
            ("move_object_room", person, obj, new_room)
        )
        self.objects.add(obj)
        self.rooms.add(new_room)

        ## 1.b & 2. Room movements of both the object and person.
        # Order is important so that person knows the object is leaving.
        # [Update world state & beliefs of all witnesses happens implicitly in leave_room()]
        # [Story Script Update already happened, hence why skip_story_script_update=True]

        ## Taking the object out of the container before moving it if needed
        # MSCLARNOTES: note that I changed order here, I do not think it affects correctness
        if container is not None and object_leaves_container_behind:
            output_flag = self.leave_container(
                obj, container, skip_story_script_update=True
            )
            assert output_flag

        ## Room departure is ordered like this so that person knows the object is leaving
        output_flag = self.leave_room(obj, room, skip_story_script_update=True)
        assert output_flag
        output_flag = self.leave_room(person, room, skip_story_script_update=True)
        assert output_flag

        ## Room entrance is ordered like this so that person knows the object has entered (they grabbed it)
        output_flag = self.enter_room(person, new_room, skip_story_script_update=True)
        assert output_flag
        output_flag = self.enter_room(
            obj, new_room, skip_story_script_update=True, is_thinking_entity=False
        )
        assert output_flag
        return True

    def update_object_state(
        self,
        person,
        obj,
        object_state_value,
        object_state_type,
        text_description,
        is_new_state_visible,
        **kwargs,
    ):
        """
        Update object state. Similar in mental state update logic to moving an object to a container.

        Limitation: this assumes the state is accumulative, but in some cases, something may stop being visible because of another change.
        """

        # adding a prefix to make these actions' sources identifiable
        object_state_type = self.GENERAL_STATE_UPDATE + " " + object_state_type

        # 0. Preconditions
        ## 0.a Preconditions about the person & object locations (object and person are in same room; state is new)
        room1 = self.world_state.get(obj, self.ROOM_LOCATION)
        room2 = self.world_state.get(person, self.ROOM_LOCATION)
        if room2 is None:
            return False  # not enforcing this can be problematic when this sentence is in the middle of a story
        if room1 is not None and room1 != room2:
            return False  # Contradicting locations
        room = room2
        if room.startswith("not("):
            return False
        # the new state value needs to be new (note that the world state for a specific property can be a list or a string)
        if self.world_state.get(obj, object_state_type) is not None and (
            object_state_value in self.world_state.get(obj, object_state_type)
            or self.world_state.get(obj, object_state_type) == object_state_value
        ):
            return False

        ## 0.b Preconditions about peeking & distracted people
        witnesses = [
            W
            for W in self.thinking_entities
            if self.world_state.get(W, self.ROOM_LOCATION) == room
        ]  # includes person
        successful_checks = self._check_basic_peeking_and_distracted_preconditions(
            witnesses, person, **kwargs
        )
        if not successful_checks:
            return False

        # 2. Update world state & beliefs of all witnesses
        self.objects.add(obj)
        self.rooms.add(room)
        self.world_state.update(obj, self.ROOM_LOCATION, room)
        self.add_property(
            object_state_type, is_new_state_visible
        )  # also tracking negatives as a check
        self.world_state.update(obj, object_state_type, object_state_value)
        for w in self._real_witnesses_after_peeking_and_distracted(witnesses, **kwargs):
            self.first_order_beliefs[w].update(
                obj, object_state_type, object_state_value
            )
            self.first_order_beliefs[w].update(obj, self.ROOM_LOCATION, room)
            for b in witnesses:
                self.second_order_beliefs[w][b].update(
                    obj, object_state_type, object_state_value
                )
                self.second_order_beliefs[w][b].update(obj, self.ROOM_LOCATION, room)

        # 1. Story script update & story script tuple representation update & update objects/containers/rooms
        self.story_script.append(text_description)
        self.story_script_tuple_representation.append(
            (
                object_state_type,
                person,
                obj,
                object_state_value,
                text_description,
                is_new_state_visible,
            )
        )
        self._add_peeking_and_distracted_story_script_and_tuple_representation(**kwargs)

        return True

    def _update_broadcast_communication_world_state_and_beliefs(
        self, topic, witnesses, **kwargs
    ):
        is_topic_abstract_knowledge = isinstance(topic, str)
        is_topic_world_state_communication = isinstance(topic, tuple)
        assert is_topic_abstract_knowledge or is_topic_world_state_communication

        # 2. Update world state & beliefs of all witnesses
        updated_knowledge = False
        if is_topic_abstract_knowledge:
            for w in set(witnesses) - set(kwargs.get("people_distracted", [])):
                updated_knowledge |= self.first_order_beliefs[w].update(
                    "", self.KNOWLEDGE, topic, replaces_previous=False
                )  # w knows about topic
                for b in witnesses:
                    updated_knowledge |= self.second_order_beliefs[w][b].update(
                        "", self.KNOWLEDGE, topic, replaces_previous=False
                    )  # w knows that b knows about topic

            # computing this separately since I do not want to count this for the "updated_knowledge" condition
            # because the action should make sense regardless of the people peeking
            for w in kwargs.get("people_peeking", []):
                self.first_order_beliefs[w].update(
                    "", self.KNOWLEDGE, topic, replaces_previous=False
                )
                for b in witnesses:
                    self.second_order_beliefs[w][b].update(
                        "", self.KNOWLEDGE, topic, replaces_previous=False
                    )

        elif is_topic_world_state_communication:
            entity, property_name, new_property_value, replaces_previous = topic
            for w in set(witnesses) - set(kwargs.get("people_distracted", [])):
                information_is_believable_for_w = True  # See Limitation!
                if information_is_believable_for_w:
                    updated_knowledge |= self.first_order_beliefs[w].update(
                        entity, property_name, new_property_value, replaces_previous
                    )  # w knows about topic
                for b in witnesses:
                    updated_knowledge |= self.second_order_beliefs[w][b].update(
                        entity, property_name, new_property_value, replaces_previous
                    )  # w knows that b knows about topic

            # computing this separately since I do not want to count this for the "updated_knowledge" condition
            # because the action should make sense regardless of the people peeking
            for w in kwargs.get("people_peeking", []):
                information_is_believable_for_w = True  # See Limitation!
                if information_is_believable_for_w:
                    updated_knowledge |= self.first_order_beliefs[w].update(
                        entity, property_name, new_property_value, replaces_previous
                    )  # w knows about topic
                for b in witnesses:
                    updated_knowledge |= self.second_order_beliefs[w][b].update(
                        entity, property_name, new_property_value, replaces_previous
                    )  # w knows that b knows about topic
        return updated_knowledge

    def private_communication(self, person1, person2, topic, **kwargs):
        """
        Communicate information to only one people, which may or may not be in the room (e.g. text message).
        The topic can be abstract or world knowledge update.

        Preconditions:
            - The two people need to be different
            - Usual peeking & distracted preconditions
            - person1 would not tell something to person2 that they believe they know

        Limitation:
            - We always assume that the information is believable.
            - This function is assumed to be called always with true information (i.e. true world state) so that
                there are no potential lies involved in a story. Support for "believable lies" could be added.
        """
        # 0. Preconditions
        ## 0.a The two people involved in the communication need to be different
        if person1 == person2:
            return False

        is_topic_abstract_knowledge = isinstance(topic, str)
        is_topic_world_state_communication = isinstance(topic, tuple)

        ## 0.c Preconditions on reasonable conditions where someone would talk about this
        ## Specifically, we check that person1 does not believe that person2 knows about this
        ## i.e. ban "George told privately to Anne that topic3. Anne told privately to George that topic3."
        if (
            person1 in self.second_order_beliefs
            and person2 in self.second_order_beliefs[person1]
        ):
            if is_topic_abstract_knowledge:
                known_topics = self.second_order_beliefs[person1][person2].get(
                    "", self.KNOWLEDGE
                )
                if known_topics is not None and topic in known_topics:
                    return False
            if is_topic_world_state_communication:
                entity, property_name, new_property_value, replaces_previous = topic
                if (
                    self.second_order_beliefs[person1][person2].get(
                        entity, property_name
                    )
                    == new_property_value
                ):
                    return False

        ## 0.b Preconditions about peeking & distracted people
        successful_checks = self._check_basic_peeking_and_distracted_preconditions(
            [person1, person2], person1, **kwargs
        )
        if not successful_checks:
            return False

        # 2. Update world state & beliefs of all witnesses
        self.add_entity(person1)
        self.add_entity(person2)
        is_topic_abstract_knowledge = isinstance(topic, str)
        is_topic_world_state_communication = isinstance(topic, tuple)
        updated_knowledge = (
            self._update_broadcast_communication_world_state_and_beliefs(
                topic, [person1, person2], **kwargs
            )
        )  # MSCLARNOTES this abstraction was checked visually to be identical
        if updated_knowledge and is_topic_abstract_knowledge:
            self.topics.add(
                topic
            )  # do not add the topics if it's a tuple, since that is info about other objects

        # 1. Story script update & story script tuple representation update & update objects/containers/rooms
        if updated_knowledge:
            if is_topic_abstract_knowledge:
                self.story_script.append(
                    f"{person1} told privately to {person2} about the {self._textifying_communication_topic(topic)}."
                )
            elif is_topic_world_state_communication:
                self.story_script.append(
                    f"{person1} told privately to {person2} that {self._textifying_communication_topic(topic)}."
                )
            else:
                assert False
            self.story_script_tuple_representation.append(
                ("private_communication", person1, person2, topic)
            )  # self._textifying_communication_topic(topic)))
            self._add_peeking_and_distracted_story_script_and_tuple_representation(
                **kwargs
            )
        return updated_knowledge

    def broadcast_communication(self, person, topic, **kwargs):
        """
        Communicate information to all other people in the room. The topic can be abstract or world knowledge update.
        Preconditions:
            - The person's room needs to be known
            - There has to be at least one other person in the room
            - Usual peeking & distracted preconditions
            - The knowledge communicated has to be novel even when ignoring peeking & distracted. This is because the person
              would not communicate something that is trivially true to everyone. Our checks on this may be overly strict.

        Limitation:
            - We always assume that the information is believable.
            - This function is assumed to be called always with true information (i.e. true world state) so that
                there are no potential lies involved in a story. Support for "believable lies" could be added.
        """

        # 0. Preconditions
        ## 0.a Preconditions about the person locations (location must be known and there has to be someone to talk to)
        room = self.world_state.get(person, self.ROOM_LOCATION)
        if room is None or room.startswith("not("):
            return False
        witnesses = [
            W
            for W in self.thinking_entities
            if self.world_state.get(W, self.ROOM_LOCATION) == room
        ]  # does not include peekers ; MSCLARNOTES changed it to thinking entities
        if len(witnesses) == 1:  # why would you speak out loud to yourself?
            return False

        ## 0.b Preconditions about peeking & distracted people
        successful_checks = self._check_basic_peeking_and_distracted_preconditions(
            witnesses, person, **kwargs
        )  # MSCLARNOTES this abstraction added extra checks on people_distracted (good!)
        if not successful_checks:
            return False

        # 2. Update world state & beliefs of all witnesses
        is_topic_abstract_knowledge = isinstance(topic, str)
        is_topic_world_state_communication = isinstance(topic, tuple)
        updated_knowledge = (
            self._update_broadcast_communication_world_state_and_beliefs(
                topic, witnesses, **kwargs
            )
        )

        # 1. Story script update & story script tuple representation update & update objects/containers/rooms
        if updated_knowledge and is_topic_abstract_knowledge:
            self.topics.add(
                topic
            )  # do not add the topics if it's a tuple, since that is info about other objects
        if updated_knowledge:
            if is_topic_abstract_knowledge:
                self.story_script.append(
                    f"{person} told out loud about the {self._textifying_communication_topic(topic)}."
                )
            elif is_topic_world_state_communication:
                self.story_script.append(
                    f"{person} told out loud that {self._textifying_communication_topic(topic)}."
                )
            self.story_script_tuple_representation.append(
                ("broadcast_communication", person, topic)
            )  # self._textifying_communication_topic(topic)))
            self._add_peeking_and_distracted_story_script_and_tuple_representation(
                **kwargs
            )
        return updated_knowledge
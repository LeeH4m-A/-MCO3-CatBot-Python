import random
import time
from typing import Dict
import numpy as np
import pygame
from utility import play_q_table
from cat_env import make_env
#############################################################################
# TODO: YOU MAY ADD ADDITIONAL IMPORTS OR FUNCTIONS HERE.                   #
#############################################################################

def getStateCoordinates(state: int):
    botRow = state // 1000
    botCol = (state % 1000) // 100
    catRow = (state % 100) // 10
    catCol = state % 10
    
    return botRow, botCol, catRow, catCol

def getManhattanDistance(state: int):
    botRow, botCol, catRow, catCol = getStateCoordinates(state)
    
    return abs(botRow - catRow) + abs(botCol - catCol)

#############################################################################
# END OF YOUR CODE. DO NOT MODIFY ANYTHING BEYOND THIS LINE.                #
#############################################################################

def train_bot(cat_name, render: int = -1):
    env = make_env(cat_type=cat_name)
    
    # Initialize Q-table with all possible states (0-9999)
    # Initially, all action values are zero.
    q_table: Dict[int, np.ndarray] = {
        state: np.zeros(env.action_space.n) for state in range(10000)
    }

    # Training hyperparameters
    episodes = 5000 # Training is capped at 5000 episodes for this project
    
    #############################################################################
    # TODO: YOU MAY DECLARE OTHER VARIABLES AND PERFORM INITIALIZATIONS HERE.   #
    #############################################################################
    # Hint: You may want to declare variables for the hyperparameters of the    #
    # training process such as learning rate, exploration rate, etc.            #
    #############################################################################
    
    # NOTE (to self): Play around with these values to see what shows up to be optimal
    alpha = 0.15
    gamma = 0.95
    epsilon = 1.0
    epsilonMin = 0.01
    epsilonDecay = 0.9992
    maxStepsPerEp = 100

    catchReward = 1000
    stepPenalty = -1
    moveCloserReward = 10
    moveAwayPenalty = -5



    #############################################################################
    # END OF YOUR CODE. DO NOT MODIFY ANYTHING BEYOND THIS LINE.                #
    #############################################################################
    
    for ep in range(1, episodes + 1):
        ##############################################################################
        # TODO: IMPLEMENT THE Q-LEARNING TRAINING LOOP HERE.                         #
        ##############################################################################
        # Hint: These are the general steps you must implement for each episode.     #
        # 1. Reset the environment to start a new episode.                           #
        # 2. Decide whether to explore or exploit.                                   #
        # 3. Take the action and observe the next state.                             #
        # 4. Since this environment doesn't give rewards, compute reward manually    #
        # 5. Update the Q-table accordingly based on agent's rewards.                #
        ############################################################################## 
        
        currentState, _ = env.reset()
        isFinished = False
        stepsTaken = 0
        
        while not isFinished and stepsTaken < maxStepsPerEp:
            # Decide to Explore or Exploit (random exploration atm)
            if random.random() < epsilon:
                chosenAction = env.action_space.sample()
            else:
                chosenAction = int(np.argmax(q_table[currentState]))
                
            # Perform Action and Observe Next State
            nextState, _, isCatCaught, isEpTimedOut, _ = env.step(chosenAction)
            isFinished = isCatCaught or isEpTimedOut
            
            # Compute Reward based on outcomes and changes in space/distance
            if isCatCaught:
                stepReward = catchReward
            else:
                prevDistanceToCat = getManhattanDistance(currentState)
                newDistanceToCat = getManhattanDistance(nextState)
            
                stepReward = stepPenalty
                if newDistanceToCat < prevDistanceToCat:
                    stepReward += moveCloserReward
                elif newDistanceToCat > prevDistanceToCat:
                    stepReward += moveAwayPenalty
            
            # Update Q-Table using the Bellman Equation
            if isFinished:
                maxFutureQValue = 0.0
            else:
                maxFutureQValue = np.max(q_table[nextState])
                
            targetQValue = stepReward + (gamma * maxFutureQValue)
            predictionError = targetQValue - q_table[currentState][chosenAction]
            q_table[currentState][chosenAction] += alpha * predictionError
            
            # Transition to the Next State
            currentState = nextState
            stepsTaken += 1
        
        # Decay epsilon value to shift focus to exploitation over time
        epsilon = max(epsilonMin, epsilon * epsilonDecay)       

        #############################################################################
        # END OF YOUR CODE. DO NOT MODIFY ANYTHING BEYOND THIS LINE.                #
        #############################################################################

        # If rendering is enabled, play an episode every 'render' episodes
        if render != -1 and (ep == 1 or ep % render == 0):
            viz_env = make_env(cat_type=cat_name)
            play_q_table(viz_env, q_table, max_steps=100, move_delay=0.02, window_title=f"{cat_name}: Training Episode {ep}/{episodes}")
            print('episode', ep)

    return q_table
import os
import asyncio
import logging

from dotenv import load_dotenv

from livekit.agents import (
    AutoSubscribe,
    JobContext,
    WorkerOptions,
    cli,
    llm,
    metrics,
)
from livekit.agents.voice import AgentSession, Agent
from livekit.plugins import openai, simli, groq, deepgram, silero, cartesia

load_dotenv()
logger = logging.getLogger("simli-avatar-agent")

async def entrypoint(ctx: JobContext):
    logger.info(f"Connecting to room {ctx.room.name}")
    
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    # Initialize Simli AvatarSession
    simli_config = simli.SimliConfig(
        api_key=os.getenv("SIMLI_API_KEY"),
        face_id=os.getenv("SIMLI_FACE_ID"),
    )

    # Setup conversational agent instructions
    agent = Agent(
        instructions=(
            "You are a helpful and engaging avatar assistant. "
            "Your interface is a video avatar powered by Simli and LiveKit. "
            "Keep your responses concise and engaging."
        )
    )

    # Setup AgentSession with best practices for interruption and turn detection
    session = AgentSession(
        vad=silero.VAD.load(),
        stt=deepgram.STT(),
        llm=openai.LLM(),
        tts=cartesia.TTS(voice=os.getenv("CARTESIA_VOICE_ID")),
        allow_interruptions=True,
        turn_handling={
            "turn_detection": "vad",
            "interruption": {
                "mode": "adaptive",
            },
        },
    )

    avatar_session = simli.AvatarSession(
        simli_config=simli_config,
    )

    # Start the Avatar session first
    await avatar_session.start(session, room=ctx.room)

    # Wait for the avatar participant to actually join and be ready
    logger.info("Waiting for avatar to join...")

    # Start the agent session with the user
    await session.start(agent, room=ctx.room)

    # Send an initial welcome message
    await asyncio.sleep(1)
    await session.say("Hello there! I'm your interactive avatar. How can I assist you today?", allow_interruptions=True)

def prewarm(proc):
    """Pre-warm models"""
    pass

if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
        )
    )

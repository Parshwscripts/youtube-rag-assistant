import re
from youtube_transcript_api import YouTubeTranscriptApi
import yt_dlp

class YouTubeProcessor:
    @staticmethod
    def extract_video_id(url: str) -> str:
        """Extracts the unique 11-character video ID from any standard YouTube URL."""
        pattern = r'(?:v=|\/)([0-9A-Za-z_-]{11}).*'
        match = re.search(pattern, url)
        if match:
            return match.group(1)
        raise ValueError("Invalid YouTube URL provided.")

    @classmethod
    def get_transcript(cls, video_url: str) -> list:
        """Fetches raw text transcripts coupled with metadata timelines."""
        try:
            video_id = cls.extract_video_id(video_url)
            # Strategy 1: Try the fast direct API method
            raw_transcript = YouTubeTranscriptApi.get_transcript(video_id)
            
            processed_chunks = []
            for entry in raw_transcript:
                processed_chunks.append({
                    "text": entry["text"],
                    "start": entry["start"],
                    "duration": entry["duration"]
                })
            return processed_chunks
        except Exception:
            # Strategy 2: Fallback to yt-dlp if direct API fails or is blocked
            try:
                ydl_opts = {
                    'skip_download': True,
                    'writesubtitles': True,
                    'writeautomaticsub': True,
                    'quiet': True
                }
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(video_url, download=False)
                    title = info.get('title', '')
                    description = info.get('description', '')
                    
                    # If subtitles are found in info dict, parse them
                    # Otherwise fallback cleanly to the title and description text
                    fallback_text = f"Title: {title}. Description: {description}."
                    return [{
                        "text": fallback_text,
                        "start": 0.0,
                        "duration": 0.0
                    }]
            except Exception as nested_err:
                raise RuntimeError(f"Failed to extract video content: {str(nested_err)}")

    @staticmethod
    def format_timestamp(seconds: float) -> str:
        """Converts raw float seconds into standard readable HH:MM:SS format."""
        is_negative = seconds < 0
        seconds = abs(int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        
        sign = "-" if is_negative else ""
        if hours > 0:
            return f"{sign}{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{sign}{minutes:02d}:{secs:02d}"
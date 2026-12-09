import React, { useMemo, useRef, useState } from 'react';
import Header from './components/Header.jsx';
import UploadControls from './components/UploadControls.jsx';
import VideoPlayer from './components/VideoPlayer.jsx';
import DualDiagnostics from './components/DualDiagnostics.jsx';
import IntegrityTimeline from './components/IntegrityTimeline.jsx';
import VerdictDossier from './components/VerdictDossier.jsx';
import AnomalyTable from './components/AnomalyTable.jsx';
import ReelOverlayView from './components/ReelOverlayView.jsx';
import { analyzeVideo, fetchReelFromUrl, uploadVideoWithProgress } from './api/client.js';

export default function App() {
  const videoRef = useRef(null);
  const [activeMode, setActiveMode] = useState('forensic');
  const [activeFileName, setActiveFileName] = useState('');
  const [reelMeta, setReelMeta] = useState(null);
  const [videoUrl, setVideoUrl] = useState('');
  const [uploadStatus, setUploadStatus] = useState('');
  const [uploadPercent, setUploadPercent] = useState(0);

  const [simulateFake, setSimulateFake] = useState(false);
  const [fakeStart, setFakeStart] = useState(35);
  const [fakeEnd, setFakeEnd] = useState(70);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [busyLabel, setBusyLabel] = useState('');
  const [urlError, setUrlError] = useState('');

  const [analysisData, setAnalysisData] = useState(null);
  const [currentTime, setCurrentTime] = useState(0);

  const handleFileSelected = async (file) => {
    const ext = file.name.split('.').pop().toLowerCase();
    if (!['mp4', 'avi', 'mov', 'mkv'].includes(ext)) {
      alert('Unsupported video format. Please upload MP4, AVI, MOV, or MKV.');
      return;
    }

    if (videoUrl.startsWith('blob:')) URL.revokeObjectURL(videoUrl);
    setActiveFileName(file.name);
    setReelMeta({ title: file.name, uploader: '@local_upload', platform: 'Uploaded Clip' });
    setVideoUrl(URL.createObjectURL(file));
    setAnalysisData(null);
    setUrlError('');
    setCurrentTime(0);
    setUploadStatus('UPLOADING');
    setUploadPercent(0);

    try {
      await uploadVideoWithProgress(file, (pct) => setUploadPercent(pct));
      setUploadPercent(100);
      setUploadStatus('STAGED');
    } catch (err) {
      setUploadStatus('ERROR');
      alert(`Upload failed: ${err.message}`);
    }
  };

  const runAnalysisForFile = async (fileName) => {
    setIsAnalyzing(true);
    setBusyLabel('Scanning AI...');
    try {
      const result = await analyzeVideo({
        fileName,
        simulateFake,
        fakeStartPercent: fakeStart,
        fakeEndPercent: fakeEnd,
      });
      setAnalysisData(result);
      setCurrentTime(0);
    } catch (err) {
      setUrlError(err.message);
      if (activeMode === 'forensic') alert(`Analysis Error: ${err.message}`);
    } finally {
      setIsAnalyzing(false);
      setBusyLabel('');
    }
  };

  const handleFetchUrlAndScan = async (url) => {
    setIsAnalyzing(true);
    setBusyLabel('Fetching Reel...');
    setUrlError('');
    try {
      const fetched = await fetchReelFromUrl(url);
      if (videoUrl.startsWith('blob:')) URL.revokeObjectURL(videoUrl);
      setActiveFileName(fetched.file_name);
      setVideoUrl(fetched.video_url);
      setReelMeta({
        title: fetched.title,
        uploader: fetched.uploader,
        platform: fetched.platform,
      });
      setUploadStatus('STAGED');
      setUploadPercent(100);
      setAnalysisData(null);
      await runAnalysisForFile(fetched.file_name);
    } catch (err) {
      setUrlError(err.message);
      setIsAnalyzing(false);
      setBusyLabel('');
    }
  };

  const seekTo = (sec) => {
    if (videoRef.current) {
      videoRef.current.currentTime = sec;
      setCurrentTime(sec);
    }
  };

  const activeFrame = useMemo(() => {
    const frames = analysisData?.frames;
    if (!frames || frames.length === 0) return null;
    return frames.reduce((prev, curr) =>
      Math.abs(curr.timestamp - currentTime) < Math.abs(prev.timestamp - currentTime) ? curr : prev
    );
  }, [analysisData, currentTime]);

  const activePreview = useMemo(() => {
    const previews = analysisData?.previews;
    if (!previews || previews.length === 0) return null;
    return previews.reduce((prev, curr) =>
      Math.abs(curr.timestamp - currentTime) < Math.abs(prev.timestamp - currentTime) ? curr : prev
    );
  }, [analysisData, currentTime]);

  return (
    <div className="dashboard-wrapper">
      <Header
        activeMode={activeMode}
        onModeChange={setActiveMode}
        hasAnalysis={Boolean(analysisData)}
      />

      {activeMode === 'reel' ? (
        <ReelOverlayView
          videoUrl={videoUrl}
          reelMeta={reelMeta}
          analysisData={analysisData}
          simulateFake={simulateFake}
          onToggleSimulate={setSimulateFake}
          onFetchUrlAndScan={handleFetchUrlAndScan}
          onRunScanOnCurrent={() => activeFileName && runAnalysisForFile(activeFileName)}
          isBusy={isAnalyzing}
          busyLabel={busyLabel}
          urlError={urlError}
        />
      ) : (
        <main className="dashboard-grid">
          <UploadControls
            activeFile={activeFileName ? { name: activeFileName } : null}
            uploadStatus={uploadStatus}
            uploadPercent={uploadPercent}
            simulateFake={simulateFake}
            fakeStart={fakeStart}
            fakeEnd={fakeEnd}
            isAnalyzing={isAnalyzing}
            onFileSelected={handleFileSelected}
            onToggleSimulate={setSimulateFake}
            onChangeStart={(v) => {
              setFakeStart(v);
              if (v >= fakeEnd) setFakeEnd(Math.min(100, v + 2));
            }}
            onChangeEnd={(v) => {
              setFakeEnd(v);
              if (v <= fakeStart) setFakeStart(Math.max(0, v - 2));
            }}
            onAnalyze={() => activeFileName && runAnalysisForFile(activeFileName)}
          />

          <VideoPlayer
            videoUrl={videoUrl}
            videoRef={videoRef}
            activeFrame={activeFrame}
            onTimeUpdate={() => setCurrentTime(videoRef.current?.currentTime || 0)}
          />

          <DualDiagnostics activePreview={activePreview} />

          <IntegrityTimeline
            frames={analysisData?.frames}
            currentTime={currentTime}
            duration={analysisData?.metadata?.duration || 0}
            onSeek={seekTo}
          />

          <VerdictDossier metadata={analysisData?.metadata} />

          <AnomalyTable
            fileName={activeFileName}
            segments={analysisData?.flagged_segments}
            onSeekSegment={(t) => {
              seekTo(t);
              videoRef.current?.play();
            }}
          />
        </main>
      )}
    </div>
  );
}

%SETUP  Add the source folders to the MATLAB path (run once per session from this folder).
%   The experiments and the checks also add them by themselves, so this is only needed to
%   call the functions in src/ directly from the command line.
root = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(root, 'src')));
addpath(fullfile(root, 'experiments'));
addpath(fullfile(root, 'checks'));
fprintf('Paths added. Try: check01_solvers, then ex01_model_problem.\n');
clear root

function ResultsOut = EvaluatePlot(Data, Results, NameTag)

    % ---------------------------
    % ---------------------------
    if isfield(Results, 'FeatureSelected')
        FeatureSelect = Results.FeatureSelected;
    else
        error('Results.FeatureSelected not found');
    end

    if isfield(Results, 'Classify')
        Classify = Results.Classify;
    else
        error('Results.Classify not found. Train classifier before calling EvaluatePlot.');
    end

    nFeat = size(Data.Inputs, 2);
    FeatureSelect = FeatureSelect(FeatureSelect >= 1 & FeatureSelect <= nFeat);

    if isempty(FeatureSelect)
        error('FeatureSelect is empty after index adjustment.');
    end

    X = Data.Inputs(:, FeatureSelect);
    T = Data.Targets;

    % ---------------------------
    % ---------------------------
    try
        [Gpred, Score] = predict(Classify, X);
    catch ME
        disp('--- ERROR in classifier prediction ---');
        disp(ME.message);
        keyboard
    end

    % ---------------------------
    % ---------------------------
    CM = confusionmat(T, Gpred);

    % ---------------------------
    % ---------------------------

    Metrics = PrecisionRecall(CM);

    ResultsOut = Metrics;
    ResultsOut.ConfMat = CM;

    % ---------------------------
    % 5) ROC / AUC
    % ---------------------------
    try
        if size(CM,1) == 2
            [~,~,~,AUC] = perfcurve(T, Score(:,1), 1);
            ResultsOut.AUC = AUC;
        else
            AUCs = zeros(1,size(CM,1));
            for c = 1:size(CM,1)
                label = (T == c);
                if numel(unique(label)) < 2
                    AUCs(c) = NaN;
                else
                    [~,~,~,AUCs(c)] = perfcurve(label, Score(:,c), 1);
                end
            end
            ResultsOut.AUC = nanmean(AUCs);
        end
    catch
        ResultsOut.AUC = NaN;
    end

    ResultsOut.Name = NameTag;
end
